import torch

from model import GPT, GPTConfig

cfg = GPTConfig(vocab_size=65, context=64, n_emb=128, n_head=4, n_layer=3, dropout=0.0)
model = GPT(cfg)
print(f"{model.num_params() / 1e6:.3f}M params")

x = torch.randint(0, cfg.vocab_size, (4, cfg.context))
y = torch.randint(0, cfg.vocab_size, (4, cfg.context))

logits, loss = model(x, y)
print('logits', tuple(logits.shape), 'loss', round(loss.item(), 4))
print('expected loss at init', round(torch.log(torch.tensor(65.0)).item(), 4))

model.eval()
out = model.generate(torch.zeros((1, 1), dtype=torch.long), 20)
print('generate', tuple(out.shape))

model.train()
a = model(x[:, :16], y[:, :16])[1]
print('short context ok', round(a.item(), 4))

model.eval()
with torch.no_grad():
    base = model(x, y)[0]
    tampered = x.clone()
    tampered[:, -1] = (tampered[:, -1] + 7) % cfg.vocab_size
    after = model(tampered, y)[0]
print('future cannot leak into past', torch.allclose(base[:, :-1, :], after[:, :-1, :], atol=1e-5))
print('last position did change', not torch.allclose(base[:, -1, :], after[:, -1, :], atol=1e-5))

if torch.cuda.is_available():
    m = model.cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        l = m(x.cuda(), y.cuda())[1]
    print('cuda bf16 ok', round(l.item(), 4))
