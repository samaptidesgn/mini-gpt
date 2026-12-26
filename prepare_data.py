import os
import numpy as np
from datasets import load_dataset
from tokenizer import BPE

# Small settings for a quick test run.
# Later, for the real run, change them to:
# N_TRAIN = 200000, N_VAL = 5000, TOK_STORIES = 20000, VOCAB = 4096
N_TRAIN = 200000
N_VAL = 5000
TOK_STORIES = 20000
VOCAB = 4096

os.makedirs('data', exist_ok=True)

def get_texts(split, n):
    ds = load_dataset('roneneldan/TinyStories', split=split, streaming=True)
    return [ex['text'] for ex in ds.take(n)]

train_texts = get_texts('train', N_TRAIN)
val_texts = get_texts('validation', N_VAL)
print('downloaded', len(train_texts), 'train stories')

tok = BPE()
tok.train(' '.join(train_texts[:TOK_STORIES]), VOCAB)
tok.save('data/tokenizer.json')
print('tokenizer ready, vocab size', tok.vocab_size)

def encode_split(texts, path):
    ids = []
    for t in texts:
        ids.extend(tok.encode(t))
        ids.append(tok.eot)
    np.array(ids, dtype=np.uint16).tofile(path)
    print(path, len(ids), 'tokens')

encode_split(train_texts, 'data/train.bin')
encode_split(val_texts, 'data/val.bin')