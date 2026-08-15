import argparse
import os

import torch

from model import GPT, GPTConfig


def resolve(target):
    if os.path.isfile(target):
        return target
    guess = os.path.join('models', target, 'ckpt.pt')
    if os.path.isfile(guess):
        return guess
    raise SystemExit(f"no checkpoint at {target} or {guess}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--prompt', default='\n')
    p.add_argument('--tokens', type=int, default=500)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--samples', type=int, default=1)
    p.add_argument('--seed', type=int, default=1337)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)

    ckpt = torch.load(resolve(args.model), map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt['cfg'])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    stoi, itos = ckpt['stoi'], ckpt['itos']
    unknown = sorted(set(args.prompt) - set(stoi))
    if unknown:
        raise SystemExit(f"prompt uses characters this model never saw: {unknown}")

    idx = torch.tensor([[stoi[c] for c in args.prompt]], dtype=torch.long, device=device)
    for _ in range(args.samples):
        out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
        print(''.join(itos[t] for t in out[0].tolist()))
        print('-' * 60)


if __name__ == '__main__':
    main()
