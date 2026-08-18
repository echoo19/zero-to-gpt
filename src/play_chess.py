import argparse
import os
import random
import re

import chess
import torch
from torch.nn import functional as F

from model import GPT, GPTConfig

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
def propose(model, stoi, itos, cfg, device, prefix, temperature, top_k):
    idx = torch.tensor([[stoi[c] for c in prefix if c in stoi]],
                       dtype=torch.long, device=device)
    token = ''
    for _ in range(10):
        logits, _ = model(idx[:, -cfg.context:])
        logits = logits[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        ch = itos[nxt.item()]
        idx = torch.cat((idx, nxt), dim=1)
        if ch in ' \n':
            if token and not NUMBERED.match(token):
                return token
            token = ''
            continue
        token += ch
    return token


def pick_move(model, stoi, itos, cfg, device, board, pgn, temperature, top_k, tries):
    prefix = pgn if pgn.endswith((' ', ';')) else pgn + ' '
    if board.turn == chess.WHITE:
        prefix += f"{board.fullmove_number}."
    rejected = []
    for _ in range(tries):
        san = propose(model, stoi, itos, cfg, device, prefix, temperature, top_k)
        try:
            move = board.parse_san(san)
            return move, board.san(move), rejected
        except Exception:
            if san:
                rejected.append(san)
    return random.choice(list(board.legal_moves)), None, rejected


def render(board, flip):
    print()
    print(board.unicode(invert_color=True, borders=False, orientation=not flip))
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model', nargs='?', default='chess')
    p.add_argument('--black', action='store_true')
    p.add_argument('--temperature', type=float, default=0.4)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--tries', type=int, default=8)
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    model, stoi, itos, cfg = load(args.model, device)
    board = chess.Board()
    pgn = ';'
    you = chess.BLACK if args.black else chess.WHITE
    fallbacks = 0

    print(f"playing {args.model} | you are {'black' if args.black else 'white'}")
    print("enter moves in algebraic notation (e4, Nf3, O-O). 'quit' to stop, 'board' to redraw.")
    render(board, args.black)

    while not board.is_game_over():
        if board.turn == you:
            try:
                raw = input('your move: ').strip()
            except EOFError:
                break
            if raw in ('quit', 'exit'):
                break
            if raw == 'board':
                render(board, args.black)
                continue
            try:
                move = board.parse_san(raw)
            except Exception:
                legal = ', '.join(board.san(m) for m in list(board.legal_moves)[:12])
                print(f"  not legal here. some options: {legal} ...")
                continue
            san = board.san(move)
        else:
            move, san, rejected = pick_move(model, stoi, itos, cfg, device, board, pgn,
                                            args.temperature, args.top_k, args.tries)
            if san is None:
                san = board.san(move)
                fallbacks += 1
                print(f"  (model failed {args.tries} times, tried {rejected}; played random {san})")
            elif rejected:
                print(f"  (rejected {rejected} before {san})")
            print(f"model plays: {san}")

        sep = '' if pgn.endswith(';') else ' '
        if board.turn == chess.WHITE:
            pgn += f"{sep}{board.fullmove_number}.{san}"
        else:
            pgn += f"{sep}{san}"
        board.push(move)
        render(board, args.black)

    print(f"result: {board.result()} ({'game over' if board.is_game_over() else 'stopped'})")
    print(f"model fell back to random {fallbacks} time(s)")
    print(pgn.strip())


if __name__ == '__main__':
    main()
