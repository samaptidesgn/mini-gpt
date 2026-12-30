import numpy as np
from datasets import load_dataset
from tokenizer import BPE

# Uses the tokenizer that matches ckpt.pt (the 4,096-piece one from Colab)
tok = BPE.load('data/tokenizer.json')
print('tokenizer pieces:', tok.vocab_size)


def get_texts(split, n):
    ds = load_dataset('roneneldan/TinyStories', split=split, streaming=True)
    return [ex['text'] for ex in ds.take(n)]


def encode_split(texts, path):
    ids = []
    for t in texts:
        ids.extend(tok.encode(t))
        ids.append(tok.eot)
    np.array(ids, dtype=np.uint16).tofile(path)
    print(path, len(ids), 'tokens')


# same 5,000 validation stories the Colab run used, plus a sample of training stories
encode_split(get_texts('validation', 5000), 'data/eval_val.bin')
encode_split(get_texts('train', 2000), 'data/eval_train.bin')