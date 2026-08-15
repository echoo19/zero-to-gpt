import argparse
import io
import os
import re
import urllib.request

import zstandard

BASE = 'https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst'

COMMENT = re.compile(r'\{[^}]*\}')
ANNOT = re.compile(r'[?!]+|\$\d+')
VARIATION = re.compile(r'\([^)]*\)')
NUMBER = re.compile(r'(\d+)\.(\.\.)?\s*')
RESULT = re.compile(r'\s*(1-0|0-1|1/2-1/2|\*)\s*$')
HEADER = re.compile(r'^\[(\w+)\s+"(.*)"\]$')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--months', nargs='+', default=['2013-01'])
    p.add_argument('--min-elo', type=int, default=1400)
    p.add_argument('--min-moves', type=int, default=10)
    p.add_argument('--max-games', type=int, default=200000)
    p.add_argument('--out', default='data/chess.txt')
    return p.parse_args()


def clean(movetext):
    s = COMMENT.sub('', movetext)
    s = VARIATION.sub('', s)
    s = ANNOT.sub('', s)
    s = RESULT.sub('', s)
    s = NUMBER.sub(lambda m: '' if m.group(2) else m.group(1) + '.', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def games(stream, min_elo, min_moves):
    headers = {}
    movetext = []
    for raw in stream:
        line = raw.rstrip('\n')
        m = HEADER.match(line)
        if m:
            if movetext:
                yield headers, ' '.join(movetext)
                headers, movetext = {}, []
            headers[m.group(1)] = m.group(2)
        elif line.strip():
            movetext.append(line.strip())
    if movetext:
        yield headers, ' '.join(movetext)


def main():
    args = parse_args()
    os.makedirs('data', exist_ok=True)

    kept = seen = 0
    chars = 0
    dctx = zstandard.ZstdDecompressor()

    with open(args.out, 'w', encoding='utf-8') as out:
        for month in args.months:
            url = BASE.format(month)
            print(f"streaming {month} ...", flush=True)
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=300) as resp:
                reader = dctx.stream_reader(resp)
                text = io.TextIOWrapper(reader, encoding='utf-8', errors='ignore')
                for headers, movetext in games(text, args.min_elo, args.min_moves):
                    seen += 1
                    if kept >= args.max_games:
                        break
                    try:
                        welo = int(headers.get('WhiteElo', 0))
                        belo = int(headers.get('BlackElo', 0))
                    except ValueError:
                        continue
                    if min(welo, belo) < args.min_elo:
                        continue
                    body = clean(movetext)
                    if body.count('.') < args.min_moves:
                        continue
                    line = ';' + body
                    out.write(line + '\n')
                    kept += 1
                    chars += len(line) + 1
                    if kept % 20000 == 0:
                        print(f"  kept {kept:,} / seen {seen:,} ({chars / 1e6:.1f}M chars)",
                              flush=True)
            if kept >= args.max_games:
                break

    print(f"{kept:,} games kept from {seen:,} seen -> {args.out} ({chars / 1e6:.2f}M chars)")
    with open(args.out, encoding='utf-8') as f:
        vocab = sorted(set(f.read()))
    print(f"vocab {len(vocab)}: {''.join(vocab)!r}")


if __name__ == '__main__':
    main()
