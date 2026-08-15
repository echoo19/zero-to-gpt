import argparse
import os
import re
import unicodedata
import urllib.request

SOURCES = {
    'shakespeare': 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
    'shakespeare-full': 'https://www.gutenberg.org/cache/epub/100/pg100.txt',
    'sherlock': 'https://www.gutenberg.org/files/1661/1661-0.txt',
    'austen': 'https://www.gutenberg.org/files/1342/1342-0.txt',
    'frankenstein': 'https://www.gutenberg.org/files/84/84-0.txt',
    'poe': 'https://www.gutenberg.org/files/2147/2147-0.txt',
}

START = re.compile(r'\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*', re.S)
END = re.compile(r'\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*', re.S)

FOLD = {
    '‘': "'", '’': "'", '‚': "'", '‛': "'",
    '“': '"', '”': '"', '„': '"',
    '–': '-', '—': '--', '―': '-', '−': '-',
    '…': '...', '•': '*', ' ': ' ',
    'æ': 'ae', 'Æ': 'AE', 'œ': 'oe', 'Œ': 'OE',
    'ß': 'ss', '™': '', '﻿': '',
}

ALLOWED = set("\n !\"$&'(),-.:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
              "abcdefghijklmnopqrstuvwxyz[]0123456789")


def strip_gutenberg(text):
    m = START.search(text)
    if m:
        text = text[m.end():]
    m = END.search(text)
    if m:
        text = text[:m.start()]
    return text.strip() + '\n'


def fold(text):
    for a, b in FOLD.items():
        text = text.replace(a, b)
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ''.join(c for c in text if c in ALLOWED)


def tidy(text):
    text = re.sub(r'[ \t]+\n', '\n', text)
    text = re.sub(r'\n[ \t]{3,}', '\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip() + '\n'


def clean_complete_works(text):
    text = strip_gutenberg(text)
    start = text.find('Contents')
    last = text.find('VENUS AND ADONIS')
    if 0 <= start < last:
        text = text[:start] + text[last + len('VENUS AND ADONIS'):]
    text = re.sub(r'\nby William Shakespeare\n', '\n', text)
    return tidy(fold(text))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*', default=list(SOURCES))
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    os.makedirs('data', exist_ok=True)
    for name in args.names:
        if name not in SOURCES:
            print(f"unknown: {name} (have {', '.join(SOURCES)})")
            continue
        path = f'data/{name}.txt'
        if os.path.exists(path) and not args.force:
            print(f"{name}: already have {path}")
            continue
        req = urllib.request.Request(SOURCES[name], headers={'User-Agent': 'Mozilla/5.0'})
        raw = urllib.request.urlopen(req, timeout=120).read().decode('utf-8', errors='ignore')
        text = raw.replace('\r\n', '\n')
        if name == 'shakespeare-full':
            text = clean_complete_works(text)
        elif name != 'shakespeare':
            text = tidy(fold(strip_gutenberg(text)))
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"{name}: {len(text):,} chars, {len(set(text))} unique -> {path}")


if __name__ == '__main__':
    main()
