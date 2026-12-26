import torch
import torch.nn.functional as F
from model import GPT, Config
from tokenizer import BPE


@torch.no_grad()
def generate(model, idx, max_new=100, temperature=1.2, top_k=40):
    model.eval()
    for _ in range(max_new):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


if __name__ == '__main__':
    ck = torch.load('ckpt.pt', map_location='cpu')
    model = GPT(Config(**ck['cfg']))
    model.load_state_dict(ck['model'])
    tok = BPE.load('data/tokenizer.json')

    prompt = torch.tensor([tok.encode('Once upon a time')])
    out = generate(model, prompt)
    print(tok.decode(out[0].tolist()))