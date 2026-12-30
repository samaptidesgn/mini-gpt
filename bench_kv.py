import time
import statistics
import torch
from model import GPT, Config
from tokenizer import BPE
from generate import generate

device = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load('ckpt.pt', map_location=device, weights_only=False)
model = GPT(Config(**ck['cfg'])).to(device)
model.load_state_dict(ck['model'])
model.eval()
tok = BPE.load('data/tokenizer.json')
assert model.cfg.vocab_size == tok.eot + 1, 'ckpt.pt and data/tokenizer.json do not match'
prompt = torch.tensor([tok.encode('Once upon a time')], device=device)
N_NEW = 200


def sync():
    if device == 'cuda':
        torch.cuda.synchronize()


# 1. correctness: with greedy decoding (top_k=1) both paths must write the same text
a = generate(model, prompt, 100, top_k=1, use_cache=False)
b = generate(model, prompt, 100, top_k=1, use_cache=True)
print('same output with and without cache:', torch.equal(a, b))

# 2. speed
def timed(use_cache):
    times = []
    for _ in range(3):
        sync(); t = time.perf_counter()
        generate(model, prompt, N_NEW, use_cache=use_cache)
        sync(); times.append(time.perf_counter() - t)
    return statistics.median(times)

generate(model, prompt, 20)  # warm-up
slow, fast = timed(False), timed(True)
print(f'device: {device}, generating {N_NEW} tokens')
print(f'no cache  : {slow:.2f} s  ({N_NEW / slow:.0f} tokens/s)')
print(f'with cache: {fast:.2f} s  ({N_NEW / fast:.0f} tokens/s)')
print(f'speed-up  : {slow / fast:.1f}x')