"""v2 training: bigger model, longer context, checkpoints to Google Drive, automatic resume.

Run:  python train.py
If Colab disconnects, run it again: it continues from the last saved step.
"""
import math
import os
import time
import numpy as np
import torch
from model import GPT, Config
from tokenizer import BPE

DATA = os.path.join('data', 'v2')
# checkpoints go to Google Drive when it is mounted (Colab), otherwise to this folder
OUT = '/content/drive/MyDrive/mini-gpt-v2' if os.path.isdir('/content/drive/MyDrive') else '.'
os.makedirs(OUT, exist_ok=True)
RESUME = os.path.join(OUT, 'resume_v2.pt')   # everything needed to continue training
BEST = os.path.join(OUT, 'ckpt_v2.pt')       # best model so far, used by app.py

tok = BPE.load(os.path.join(DATA, 'tokenizer.json'))
tok_list = [[a, b, i] for (a, b), i in tok.merges.items()]   # saved inside the checkpoint
device = 'cuda' if torch.cuda.is_available() else 'cpu'

if device == 'cuda':
    # about 27M parameters: 8 layers, 8 heads, 512 dimensions, 512-token context
    cfg = Config(vocab_size=tok.eot + 1, block_size=512, n_layer=8, n_head=8, n_embd=512, dropout=0.0)
    B, max_iters = 32, 12000
else:
    # tiny settings, only to check on a laptop that everything runs
    cfg = Config(vocab_size=tok.eot + 1, block_size=128, n_layer=2, n_head=2, n_embd=64, dropout=0.0)
    B, max_iters = 8, 100
T = cfg.block_size
warmup = max_iters // 25
max_lr, min_lr = 6e-4, 6e-5
eval_every = max(max_iters // 24, 10)
eval_iters = 40

train_data = np.memmap(os.path.join(DATA, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(DATA, 'val.bin'), dtype=np.uint16, mode='r')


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


def save(obj, path):
    """Write to a temporary file first, so a disconnect mid-save can't break the old file."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


model = GPT(cfg).to(device)
print(device, '|', round(sum(p.numel() for p in model.parameters()) / 1e6, 1), 'M parameters')

opt = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

use_amp = device == 'cuda'
use_bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8
dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=use_amp and not use_bf16)

start, best_val = 0, float('inf')
if os.path.exists(RESUME):
    ck = torch.load(RESUME, map_location=device, weights_only=False)
    assert ck['cfg'] == cfg.__dict__, 'resume_v2.pt was made with different settings'
    assert ck['tokenizer'] == tok_list, 'resume_v2.pt was made with a different tokenizer'
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    scaler.load_state_dict(ck['scaler'])
    start, best_val = ck['iter'], ck['best_val']
    print(f'resuming from step {start} (best val so far {best_val:.3f})')
    del ck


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


t0 = time.time()
for it in range(start, max_iters + 1):
    for g in opt.param_groups:
        g['lr'] = get_lr(it)

    if it % eval_every == 0 and (it > start or it == 0):
        L = estimate_loss()
        done = it - start
        left = (time.time() - t0) / done * (max_iters - it) / 60 if done else 0
        print(f"step {it}: train {L['train']:.3f}  val {L['val']:.3f}  "
              f"perplexity {math.exp(L['val']):.2f}  (about {left:.0f} min left)")
        if L['val'] < best_val:
            best_val = L['val']
            save({'model': model.state_dict(), 'cfg': cfg.__dict__, 'tokenizer': tok_list,
                  'version': 2, 'iter': it, 'val': best_val}, BEST)
        save({'model': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
              'cfg': cfg.__dict__, 'tokenizer': tok_list, 'iter': it, 'best_val': best_val}, RESUME)
        if it == max_iters:
            break

    x, y = get_batch('train')
    with torch.autocast(device_type=device, dtype=dtype, enabled=use_amp):
        _, loss, _ = model(x, y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()

print('finished. best val loss', round(best_val, 3), '| best model saved to', BEST)
