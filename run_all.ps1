$py = ".\.venv\Scripts\python.exe"

$runs = @(
    @{ data = "data/sherlock.txt";     name = "sherlock";     preset = "micro"; iters = 15000 },
    @{ data = "data/austen.txt";       name = "austen";       preset = "micro"; iters = 15000 },
    @{ data = "data/frankenstein.txt"; name = "frankenstein"; preset = "nano";  iters = 10000 }
)

foreach ($r in $runs) {
    & $py -u src\train.py --data $r.data --name $r.name --preset $r.preset `
        --max-iters $r.iters --eval-interval 1000 --warmup 200
}

& $py src\compare.py
