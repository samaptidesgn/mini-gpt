import math
import numpy as np
import torch
from model import GPT, Config
from tokenizer import BPE

tok = BPE.load('data/tokenizer.json')
cfg = Config(vocab_size=tok.eot + 1)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# settings: small on a laptop, bigger on a GPU
T = cfg.block_size
if device == 'cuda':
    B, max_iters = 64, 5000
else:
    B, max_iters = 8, 200
warmup = max_iters // 25
max_lr, min_lr = 1e-3, 1e-4
eval_every = max(max_iters // 20, 10)
eval_iters = 20

train_data = np.memmap('data/train.bin', dtype=np.uint16, mode='r')
val_data = np.memmap('data/val.bin', dtype=np.uint16, mode='r')


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(d[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def get_lr(it):
    if it < warmup:
        return max_lr * (it + 1) / warmup
    r = (it - warmup) / max(1, max_iters - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * r))


model = GPT(cfg).to(device)
print(device, '|', sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')

opt = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

use_amp = device == 'cuda'
use_bf16 = use_amp and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=use_amp and not use_bf16)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ('train', 'val'):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split)
            with torch.autocast(device_type=device, dtype=dtype, enabled=use_amp):
                _, l, _ = model(x, y)
            losses.append(l.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


for it in range(max_iters + 1):
    for g in opt.param_groups:
        g['lr'] = get_lr(it)

    if it % eval_every == 0:
        L = estimate_loss()
        print(f"step {it}: train {L['train']:.3f}  val {L['val']:.3f}  perplexity {math.exp(L['val']):.1f}")
        torch.save({'model': model.state_dict(), 'cfg': cfg.__dict__}, 'ckpt.pt')

    x, y = get_batch('train')
    with torch.autocast(device_type=device, dtype=dtype, enabled=use_amp):
        _, loss, _ = model(x, y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
