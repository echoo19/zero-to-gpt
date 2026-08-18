import argparse
import re

import chess

MOVE = re.compile(r'\d+\.|\s+')


def moves_of(line):
    return [t for t in MOVE.split(line.lstrip(';')) if t]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/chess.txt')
    p.add_argument('--games', type=int, default=2000)
    args = p.parse_args()

    ok = bad = plies = 0
    failures = []

    with open(args.data, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= args.games:
                break
            board = chess.Board()
            try:
                for san in moves_of(line.strip()):
                    board.push_san(san)
                    plies += 1
                ok += 1
            except Exception as e:
                bad += 1
                if len(failures) < 5:
                    failures.append((i, str(e)[:80]))

    total = ok + bad
    print(f"{ok}/{total} games replay cleanly ({100 * ok / max(1, total):.2f}%), {plies:,} plies")
    for i, err in failures:
        print(f"  line {i}: {err}")


if __name__ == '__main__':
    main()
