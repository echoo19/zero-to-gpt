# zero-to-gpt

char-level GPTs trained from scratch on one rtx 4070 ti.

this is where i landed after working through karpathy's zero to hero series:
[micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0),
[makemore](https://www.youtube.com/watch?v=PaCmpygFfXo),
[makemore 2](https://www.youtube.com/watch?v=TCH_1BHY58I),
[makemore 3](https://www.youtube.com/watch?v=P6sfmUTpUmc), then
[let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY). only the last one is in
this repo.

## organization

- `notes/` the follow-along jupyter notebooks, outputs included. data and tokenizer, bigram
  baseline, self-attention, then the full transformer.
- `src/` the cleaned up python. `model.py` keeps the lecture's architecture so it stays
  readable; `train.py` adds lr decay, grad clipping, bf16, and checkpointing.
- `data/` raw text. `models/` one folder per trained model.
- `SPEC.md` the actual reference: presets, corpus sizing, what the loss should look like.

## models

| model | corpus | params | steps | val | time |
|---|---|---|---|---|---|
| shakespeare | tinyshakespeare, 1.1M chars | 10.8M | 6000 | 1.4856 | 10 min |
| shakespeare2 | complete works, 5.3M chars | 10.8M | 20000 | 1.3235 | 31 min |

both are 6 layers, 6 heads, 384 wide, 256 context. v2 is the same model on 5x the data and
it's noticeably better: it picked up stage directions and holds a consistent cast across a
scene. val loss isn't comparable between them though, since the vocab and validation split
both changed.

## running it

```powershell
.\.venv\Scripts\python.exe src\sample.py shakespeare2 --prompt "HAMLET." --tokens 500
```

`--temperature` is the fun one. 0.5 is stiff, 0.8 is good, 1.2 starts making up words.

training something new:

```powershell
.\.venv\Scripts\python.exe src\fetch_data.py sherlock
.\.venv\Scripts\python.exe -u src\train.py --data data/sherlock.txt --name sherlock --preset micro --max-iters 15000
```

presets are `nano`, `micro`, `small`, `medium`. kill a run whenever and add `--resume` to
continue from the last eval.
