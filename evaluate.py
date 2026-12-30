import math
import numpy as np
import torch
from model import GPT, Config
from tokenizer import BPE

device = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load('ckpt.pt', map_location=device, weights_only=False)
cfg = Config(**ck['cfg'])
model = GPT(cfg).to(device)
model.load_state_dict(ck['model'])
model.eval()
T = cfg.block_size

tok = BPE.load('data/tokenizer.json')
assert cfg.vocab_size == tok.eot + 1, (
    f'ckpt.pt expects {cfg.vocab_size} tokens but data/tokenizer.json has {tok.eot + 1}: wrong pair')


@torch.no_grad()
def avg_loss(path, n_windows, seed):
    d = np.memmap(path, dtype=np.uint16, mode='r')
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(d) - T - 1, (n_windows,), generator=g).tolist()
    total, count = 0.0, 0
    for i in range(0, n_windows, 16):
        chunk = starts[i:i + 16]
        x = torch.stack([torch.from_numpy(d[s:s + T].astype(np.int64)) for s in chunk]).to(device)
        y = torch.stack([torch.from_numpy(d[s + 1:s + 1 + T].astype(np.int64)) for s in chunk]).to(device)
        _, loss, _ = model(x, y)
        total += loss.item() * len(chunk)
        count += len(chunk)
    return total / count


N = 800   # 800 windows of 256 tokens = about 200,000 tokens per split
tr = avg_loss('data/eval_train.bin', N, seed=0)
va = avg_loss('data/eval_val.bin', N, seed=0)
print(f'parameters : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M')
print(f'train loss : {tr:.3f}   perplexity {math.exp(tr):.2f}')
print(f'val loss   : {va:.3f}   perplexity {math.exp(va):.2f}')
print(f'gap (val - train): {va - tr:+.3f}   (small gap = not memorizing)')