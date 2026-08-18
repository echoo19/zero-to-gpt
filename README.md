# zero-to-gpt

char-level GPTs trained from scratch on one rtx 4070 ti.

this is where i landed after working through karpathy's zero to hero series.

## what i followed

- [micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)
- [makemore](https://www.youtube.com/watch?v=PaCmpygFfXo)
- [makemore 2](https://www.youtube.com/watch?v=TCH_1BHY58I)
- [makemore 3](https://www.youtube.com/watch?v=P6sfmUTpUmc)
- [let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)

only the last one is in this repo. [nanoGPT](https://github.com/karpathy/nanoGPT) is the
tidied up version of that lecture and is where the training script picks up the parts the
video skips, like decaying the learning rate and being able to stop a run and pick it back
up. the chess model came out of adam karvonen's
[chess-gpt's internal world model](https://adamkarvonen.github.io/machine_learning/2024/01/03/chess-world-models.html),
which trains a model this small on chess notation and finds it plays legal chess. the games
are from the [lichess database](https://database.lichess.org).

## organization

- `notes/` the follow-along jupyter notebooks, outputs included. data and tokenizer, bigram
  baseline, self-attention, then the full transformer.
- `src/` the cleaned up python. `model.py` keeps the lecture's architecture so it stays
  readable; `train.py` adds lr decay, grad clipping, bf16, and checkpointing.
  `fetch_chess.py` and `eval_chess.py` are the pgn pipeline and the legality check.
- `data/` raw text. `models/` one folder per trained model, weights included.

## models

| model | corpus | params | steps | val | time |
|---|---|---|---|---|---|
| shakespeare | tinyshakespeare, 1.1M chars | 10.8M | 6000 | 1.4856 | 10 min |
| shakespeare2 | complete works, 5.3M chars | 10.8M | 20000 | 1.3235 | 31 min |
| chess | lichess pgn, 80M chars | 10.9M | 20000 | 0.5162 | 13 min |
| chess2 | lichess pgn, 518M chars | 10.9M | 180000 | 0.4271 | 108 min |

the shakespeares are 6 layers, 6 heads, 384 wide, 256 context. v2 is the same model on 5x
the data and it's noticeably better: it picked up stage directions and holds a consistent
cast across a scene. val loss isn't comparable between them though, since the vocab and
validation split both changed.

the chess models are the same size with a longer context, so a whole game fits. they get one
game per line and nothing else: no board, no rules, no results, just the moves. loss doesn't
say much here, so `eval_chess.py` checks the output against python-chess instead. chess2
answers a real position with a legal move about 97% of the time, and plays 22 to 27 moves
into a game of its own before it makes one up. untrained it is at zero. the longer context is
also why `--flash` exists, the lecture's attention gets slow at that length.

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

presets are `nano`, `micro`, `small`, `medium`, `chess`. kill a run whenever and add
`--resume` to continue from the last eval.

chess needs the corpus built first, then trains with `--flash` and is scored separately:

```powershell
.\.venv\Scripts\python.exe src\fetch_chess.py --months 2013-01 --max-games 200000
.\.venv\Scripts\python.exe -u src\train.py --data data/chess.txt --name chess --preset chess --max-iters 20000 --flash
.\.venv\Scripts\python.exe src\eval_chess.py chess2
```

`play_chess.py` plays it in the terminal. it's blindfold on the model's side, all it ever
sees is the move list.
