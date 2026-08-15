import argparse
import os
import re
import urllib.request

SOURCES = {
    'shakespeare': 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
    'sherlock': 'https://www.gutenberg.org/files/1661/1661-0.txt',
    'austen': 'https://www.gutenberg.org/files/1342/1342-0.txt',
    'frankenstein': 'https://www.gutenberg.org/files/84/84-0.txt',
    'poe': 'https://www.gutenberg.org/files/2147/2147-0.txt',
}

START = re.compile(r'\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*', re.S)
END = re.compile(r'\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*', re.S)


def strip_gutenberg(text):
    m = START.search(text)
    if m:
        text = text[m.end():]
    m = END.search(text)
    if m:
        text = text[:m.start()]
    return text.strip() + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*', default=list(SOURCES))
    args = p.parse_args()

    os.makedirs('data', exist_ok=True)
    for name in args.names:
        if name not in SOURCES:
            print(f"unknown: {name} (have {', '.join(SOURCES)})")
            continue
        path = f'data/{name}.txt'
        if os.path.exists(path):
            print(f"{name}: already have {path}")
            continue
        req = urllib.request.Request(SOURCES[name], headers={'User-Agent': 'Mozilla/5.0'})
        raw = urllib.request.urlopen(req, timeout=60).read().decode('utf-8', errors='ignore')
        text = raw.replace('\r\n', '\n')
        if name != 'shakespeare':
            text = strip_gutenberg(text)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"{name}: {len(text):,} chars, {len(set(text))} unique -> {path}")


if __name__ == '__main__':
    main()
