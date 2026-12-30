import torch
import torch.nn.functional as F
from model import GPT, Config
from tokenizer import BPE


@torch.no_grad()
def generate(model, idx, max_new=100, temperature=0.8, top_k=40, use_cache=True):
    model.eval()
    block = model.cfg.block_size
    past = None
    inp = idx
    for _ in range(max_new):
        if use_cache:
            # the cache can only hold block_size positions, so stop there
            if idx.size(1) >= block:
                break
            logits, _, present = model(inp, past=past)
        else:
            inp = idx[:, -block:]          # no cache: re-read the last block_size tokens
            logits, _, present = model(inp)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
        if use_cache:
            past, inp = present, nxt       # next round: feed only the new token
    return idx


if __name__ == '__main__':
    ck = torch.load('ckpt.pt', map_location='cpu', weights_only=False)
    model = GPT(Config(**ck['cfg']))
    model.load_state_dict(ck['model'])
    tok = BPE.load('data/tokenizer.json')
    assert model.cfg.vocab_size == tok.eot + 1, 'ckpt.pt and data/tokenizer.json do not match'

    prompt = torch.tensor([tok.encode('Once upon a time')])
    out = generate(model, prompt, max_new=200)
    print(tok.decode(out[0].tolist()))