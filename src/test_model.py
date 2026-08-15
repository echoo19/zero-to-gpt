import torch

from model import GPT, GPTConfig


def check(flash):
    label = 'flash' if flash else 'lecture'
    cfg = GPTConfig(vocab_size=65, context=64, n_emb=128, n_head=4, n_layer=3,
                    dropout=0.0, flash=flash)
    model = GPT(cfg)
    print(f"[{label}] {model.num_params() / 1e6:.3f}M params")

    x = torch.randint(0, cfg.vocab_size, (4, cfg.context))
    y = torch.randint(0, cfg.vocab_size, (4, cfg.context))

    logits, loss = model(x, y)
    expected = torch.log(torch.tensor(float(cfg.vocab_size))).item()
    print(f"[{label}] logits {tuple(logits.shape)} loss {loss.item():.4f} "
          f"(expected ~{expected:.4f})")
    assert abs(loss.item() - expected) < 0.5

    model.eval()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 20)
    assert out.shape == (1, 21)

    short = model(x[:, :16], y[:, :16])[1]
    print(f"[{label}] short context ok {short.item():.4f}")

    with torch.no_grad():
        base = model(x, y)[0]
        tampered = x.clone()
        tampered[:, -1] = (tampered[:, -1] + 7) % cfg.vocab_size
        after = model(tampered, y)[0]
    past_safe = torch.allclose(base[:, :-1, :], after[:, :-1, :], atol=1e-4)
    last_moved = not torch.allclose(base[:, -1, :], after[:, -1, :], atol=1e-5)
    print(f"[{label}] future cannot leak into past {past_safe}")
    print(f"[{label}] last position did change {last_moved}")
    assert past_safe and last_moved

    if torch.cuda.is_available():
        m = model.cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            l = m(x.cuda(), y.cuda())[1]
        print(f"[{label}] cuda bf16 ok {l.item():.4f}")


check(False)
print()
check(True)
