import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import GPT, GPTConfig

PRESETS = {
    'nano': dict(context=128, n_emb=128, n_head=4, n_layer=4, dropout=0.1, batch_size=64),
    'micro': dict(context=192, n_emb=256, n_head=8, n_layer=4, dropout=0.15, batch_size=64),
    'small': dict(context=256, n_emb=384, n_head=6, n_layer=6, dropout=0.2, batch_size=64),
    'medium': dict(context=384, n_emb=512, n_head=8, n_layer=8, dropout=0.2, batch_size=32),
    'chess': dict(context=512, n_emb=384, n_head=6, n_layer=6, dropout=0.0, batch_size=32),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/shakespeare.txt')
    p.add_argument('--name', default=None)
    p.add_argument('--preset', default='micro', choices=list(PRESETS))
    p.add_argument('--max-iters', type=int, default=5000)
    p.add_argument('--eval-interval', type=int, default=500)
    p.add_argument('--eval-iters', type=int, default=200)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--flash', action='store_true')
    return p.parse_args()


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    ratio = (step - args.warmup) / max(1, args.max_iters - args.warmup)
    return 0.1 * args.lr + 0.5 * (1.0 + math.cos(math.pi * min(ratio, 1.0))) * 0.9 * args.lr


def main():
    args = parse_args()
    name = args.name or os.path.splitext(os.path.basename(args.data))[0] + '-' + args.preset
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)

    with open(args.data, 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join(itos[i] for i in l)

    assert len(chars) <= 256 and max(ord(c) for c in chars) < 256
    lut = np.zeros(256, dtype=np.uint8)
    for ch, i in stoi.items():
        lut[ord(ch)] = i
    data = torch.from_numpy(lut[np.frombuffer(text.encode('latin-1'), dtype=np.uint8)])
    del text

    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]

    p = PRESETS[args.preset]
    batch_size = p['batch_size']
    cfg = GPTConfig(vocab_size=len(chars), context=p['context'], n_emb=p['n_emb'],
                    n_head=p['n_head'], n_layer=p['n_layer'], dropout=p['dropout'],
                    flash=args.flash)

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - cfg.context - 1, (batch_size,))
        x = torch.stack([d[i:i + cfg.context] for i in ix])
        y = torch.stack([d[i + 1:i + cfg.context + 1] for i in ix])
        return x.to(device).long(), y.to(device).long()

    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = device == 'cuda'

    outdir = os.path.join('models', name)
    os.makedirs(outdir, exist_ok=True)
    last_path = os.path.join(outdir, 'last.pt')
    best_path = os.path.join(outdir, 'ckpt.pt')

    start_step = 0
    best_val = float('inf')
    history = []
    elapsed_before = 0.0

    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if device == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(state['cuda_rng'])
        start_step = state['step']
        best_val = state['best_val']
        history = state['history']
        elapsed_before = state.get('elapsed', 0.0)
        print(f"[{name}] resumed from step {start_step}, best val {best_val:.4f}")

    @torch.no_grad()
    def eval_loss():
        out = {}
        model.eval()
        for split in ('train', 'val'):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                xb, yb = get_batch(split)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                    _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    print(f"[{name}] vocab {len(chars)} | {len(data):,} chars | "
          f"{model.num_params() / 1e6:.2f}M params | {device} | steps {start_step}->{args.max_iters}")

    t0 = time.time()

    def elapsed():
        return elapsed_before + time.time() - t0

    for step in range(start_step, args.max_iters + 1):
        lr = lr_at(step, args)
        for g in optimizer.param_groups:
            g['lr'] = lr

        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = eval_loss()
            history.append({'step': step, **losses, 'lr': lr})
            flag = ''
            if losses['val'] < best_val:
                best_val = losses['val']
                torch.save({'cfg': cfg.__dict__, 'model': model.state_dict(), 'stoi': stoi,
                            'itos': itos, 'step': step, 'val': best_val}, best_path)
                flag = ' *'
            print(f"[{name}] step {step:6d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr {lr:.2e} | {elapsed() / 60:6.1f}m{flag}",
                  flush=True)

            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'cpu_rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None,
                        'step': step, 'best_val': best_val, 'history': history,
                        'elapsed': elapsed()}, last_path)

            with open(os.path.join(outdir, 'run.json'), 'w') as f:
                json.dump({'name': name, 'data': args.data, 'preset': args.preset,
                           'params': model.num_params(), 'best_val': best_val,
                           'minutes': elapsed() / 60, 'max_iters': args.max_iters,
                           'lr': args.lr, 'batch_size': batch_size,
                           'cfg': cfg.__dict__, 'history': history}, f, indent=2)

        if step == args.max_iters:
            break

        xb, yb = get_batch('train')
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample = decode(model.generate(start, 2000, temperature=0.8, top_k=40)[0].tolist())
    with open(os.path.join(outdir, 'sample.txt'), 'w', encoding='utf-8') as f:
        f.write(sample)

    print(sample[:1000])
    print(f"[{name}] best val {best_val:.4f} at step {ckpt['step']} -> {best_path}")


if __name__ == '__main__':
    main()
