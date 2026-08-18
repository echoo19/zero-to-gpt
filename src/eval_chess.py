import argparse
import os
import re

import chess
import torch
from torch.nn import functional as F

from model import GPT, GPTConfig

MOVE = re.compile(r'\d+\.|\s+')
NUMBERED = re.compile(r'^\d+\.$')
PREFIXED = re.compile(r'^\d+\.')


def san_of(token):
    return PREFIXED.sub('', token)


def resolve(target):
    if os.path.isfile(target):
        return target
    guess = os.path.join('models', target, 'ckpt.pt')
    if os.path.isfile(guess):
        return guess
    raise SystemExit(f"no checkpoint at {target} or {guess}")


def load(target, device):
    ckpt = torch.load(resolve(target), map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt['cfg'])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt['stoi'], ckpt['itos'], cfg


@torch.no_grad()
def next_char(model, idx, stoi, itos, temperature, top_k, cfg):
    logits, _ = model(idx[:, -cfg.context:])
    logits = logits[:, -1, :] / temperature
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('inf')
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def encode(s, stoi, device):
    return torch.tensor([[stoi[c] for c in s if c in stoi]], dtype=torch.long, device=device)


def selfplay(model, stoi, itos, cfg, device, temperature, top_k, max_plies):
    board = chess.Board()
    idx = encode(';1.', stoi, device)
    budget = 8 * max_plies + 64
    token = ''
    plies = 0
    illegal = None
    ended = False

    while plies < max_plies and budget > 0:
        nxt = next_char(model, idx, stoi, itos, temperature, top_k, cfg)
        ch = itos[nxt.item()]
        idx = torch.cat((idx, nxt), dim=1)
        budget -= 1
        if ch == '\n':
            illegal = None if plies else 'empty game'
            ended = True
            break
        if ch != ' ':
            token += ch
            if len(token) > 8:
                illegal = token
                break
            continue
        san = san_of(token)
        if not san:
            token = ''
            continue
        try:
            board.push_san(san)
            plies += 1
        except Exception:
            illegal = token
            break
        token = ''

    if illegal is None and not ended and plies < max_plies and budget <= 0:
        illegal = 'ran out of characters'

    return plies, illegal, board, ended


def prefix_test(model, stoi, itos, cfg, device, data, samples, temperature, top_k, seed):
    import random
    rng = random.Random(seed)
    legal = total = 0

    with open(data, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    lines = lines[-5000:]

    for _ in range(samples):
        line = rng.choice(lines)
        tokens = line.lstrip(';').split()
        if len(tokens) < 12:
            continue
        cut = rng.randint(6, min(len(tokens) - 1, 60))

        board = chess.Board()
        try:
            for tok in tokens[:cut]:
                board.push_san(san_of(tok))
        except Exception:
            continue

        prefix = ';' + ' '.join(tokens[:cut]) + ' '
        m = PREFIXED.match(tokens[cut])
        if m:
            prefix += m.group(0)

        idx = encode(prefix, stoi, device)
        token = ''
        for _ in range(10):
            ch = itos[next_char(model, idx, stoi, itos, temperature, top_k, cfg).item()]
            idx = torch.cat((idx, encode(ch, stoi, device)), dim=1)
            if ch in ' \n':
                if token:
                    break
                continue
            token += ch

        total += 1
        try:
            board.push_san(san_of(token))
            legal += 1
        except Exception:
            pass

    return legal, total


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--data', default='data/chess.txt')
    p.add_argument('--games', type=int, default=20)
    p.add_argument('--samples', type=int, default=200)
    p.add_argument('--max-plies', type=int, default=120)
    p.add_argument('--temperature', type=float, default=0.5)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--seed', type=int, default=1337)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    model, stoi, itos, cfg = load(args.model, device)

    print(f"self-play from the opening, {args.games} games, temp {args.temperature}")
    depths = []
    for g in range(args.games):
        plies, illegal, board, ended = selfplay(model, stoi, itos, cfg, device,
                                                args.temperature, args.top_k, args.max_plies)
        depths.append(plies)
        if illegal:
            why = f"illegal: {illegal!r}"
        elif ended:
            why = f"model ended the game, {board.result()}"
        else:
            why = f"hit the {args.max_plies}-ply cap"
        print(f"  game {g + 1:3d}: {plies:3d} legal plies  ({why})")

    depths.sort()
    mean = sum(depths) / len(depths)
    print(f"\nlegal plies before first illegal move:")
    print(f"  mean {mean:.1f} | median {depths[len(depths) // 2]} | "
          f"best {depths[-1]} | worst {depths[0]}")

    if os.path.exists(args.data):
        legal, total = prefix_test(model, stoi, itos, cfg, device, args.data,
                                   args.samples, args.temperature, args.top_k, args.seed)
        pct = 100 * legal / max(1, total)
        print(f"\nnext-move legality from real positions: {legal}/{total} ({pct:.1f}%)")


if __name__ == '__main__':
    main()
