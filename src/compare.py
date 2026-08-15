import glob
import json
import os

rows = []
for path in sorted(glob.glob(os.path.join('models', '*', 'run.json'))):
    with open(path) as f:
        rows.append(json.load(f))

if not rows:
    raise SystemExit('no runs under models/ yet')

rows.sort(key=lambda r: r['best_val'])

print(f"{'model':<26}{'preset':<9}{'params':>9}{'val':>9}{'mins':>8}{'steps':>8}")
print('-' * 69)
for r in rows:
    last = r['history'][-1]['step'] if r.get('history') else 0
    print(f"{r['name']:<26}{r['preset']:<9}{r['params'] / 1e6:>8.2f}M"
          f"{r['best_val']:>9.4f}{r['minutes']:>8.1f}{last:>8}")
