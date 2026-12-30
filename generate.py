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


def load(path, device='cpu'):
    """Load a checkpoint. v2 checkpoints carry their own tokenizer; v1 ones use data/tokenizer.json.
    Returns (model, tokenizer, version)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = GPT(Config(**ck['cfg']))
    model.load_state_dict(ck['model'])
    model.to(device).eval()
    if 'tokenizer' in ck:
        tok = BPE({(a, b): i for a, b, i in ck['tokenizer']})
    else:
        tok = BPE.load('data/tokenizer.json')
    assert model.cfg.vocab_size == tok.eot + 1, f'{path} and its tokenizer do not match'
    return model, tok, ck.get('version', 1)


if __name__ == '__main__':
    from story_format import build_prompt
    model, tok, version = load('ckpt_v2.pt')
    prompt = build_prompt(words='tree, ball, happy', features='Dialogue',
                          summary='A girl and her dog find a lost ball under a big tree.')
    ids = tok.encode(prompt)
    out = generate(model, torch.tensor([ids]), max_new=300)[0].tolist()
    if tok.eot in out[len(ids):]:
        out = out[:len(ids) + out[len(ids):].index(tok.eot)]
    print(tok.decode(out))
