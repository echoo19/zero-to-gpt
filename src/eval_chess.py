import argparse
import os
import re

import chess
import torch
from torch.nn import functional as F

from model import GPT, GPTConfig

MOVE = re.compile(r'\d+\.|\s+')
NUMBERED = re.compile(r'^\d+\.$')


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

    while plies < max_plies and budget > 0:
        nxt = next_char(model, idx, stoi, itos, temperature, top_k, cfg)
        ch = itos[nxt.item()]
        idx = torch.cat((idx, nxt), dim=1)
        budget -= 1
        if ch == '\n':
            break
        if ch != ' ':
            token += ch
            if len(token) > 8:
                illegal = token
                break
            continue
        if not token or NUMBERED.match(token):
            token = ''
            continue
        try:
            board.push_san(token)
            plies += 1
        except Exception:
            illegal = token
            break
        token = ''

    if illegal is None and plies < max_plies and budget <= 0:
        illegal = 'ran out of characters'

    return plies, illegal, board


def prefix_test(model, stoi, itos, cfg, device, data, samples, temperature, top_k, seed):
    import random
    rng = random.Random(seed)
    legal = total = 0

    with open(data, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    lines = lines[-5000:]

    for _ in range(samples):
        line = rng.choice(lines)
        tokens = [t for t in MOVE.split(line.lstrip(';')) if t]
        if len(tokens) < 12:
            continue
        cut = rng.randint(6, min(len(tokens) - 1, 60))
        board = chess.Board()
        try:
            for san in tokens[:cut]:
                board.push_san(san)
        except Exception:
            continue

        prefix = line[:len(';')]
        played = 0
        i = 0
        while played < cut and i < len(line):
            i += 1
            prefix = line[:i]
            played = len([t for t in MOVE.split(prefix.lstrip(';')) if t and not NUMBERED.match(t)])
        prefix = line[:i]

        idx = encode(prefix, stoi, device)
        token = ''
        move = None
        for _ in range(12):
            nxt = next_char(model, idx, stoi, itos, temperature, top_k, cfg)
            ch = itos[nxt.item()]
            idx = torch.cat((idx, nxt), dim=1)
            if ch in ' \n':
                if token and not NUMBERED.match(token):
                    move = token
                    break
                token = ''
                continue
            token += ch
        if move is None:
            move = token

        total += 1
        try:
            board.push_san(move)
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
        plies, illegal, board = selfplay(model, stoi, itos, cfg, device,
                                         args.temperature, args.top_k, args.max_plies)
        depths.append(plies)
        why = f"illegal: {illegal!r}" if illegal else 'reached cap'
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
