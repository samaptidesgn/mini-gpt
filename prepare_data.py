"""v2 data: TinyStories-Instruct, cleaned with ftfy and put in the format from story_format.py.

Real run (Colab):        python prepare_data.py
Quick test (laptop):     python prepare_data.py small

Everything goes into data/v2/, so the v1 files in data/ are not touched.
"""
import os
import sys
import json
from array import array
import fsspec
from ftfy import fix_text
from tqdm import tqdm
from tokenizer import BPE
from story_format import to_example

if 'small' in sys.argv:
    N_TRAIN, N_VAL, TOK_EXAMPLES, VOCAB = 2000, 200, 1000, 1000
else:
    N_TRAIN, N_VAL, TOK_EXAMPLES, VOCAB = 600000, 5000, 20000, 4096

OUT = os.path.join('data', 'v2')
URL = 'hf://datasets/roneneldan/TinyStoriesInstruct/'
FILES = {'train': URL + 'TinyStories-Instruct-train.txt',
         'validation': URL + 'TinyStories-Instruct-valid.txt'}
END = '<|endoftext|>'


def read_examples(split, n):
    """Stream the raw text file line by line and cut it into examples at each END marker."""
    examples, lines = [], []
    bar = tqdm(total=n, desc=f'reading {split}')
    # encoding='utf-8' is needed on Windows, which would otherwise read the file as cp1252
    with fsspec.open(FILES[split], 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\r\n').split(END)
            lines.append(parts[0])
            for part in parts[1:]:                   # an END marker was on this line
                ex = to_example(lines)
                if ex:
                    examples.append(fix_text(ex))    # repairs garbled characters like â€œ
                    bar.update(1)
                    if len(examples) >= n:
                        bar.close()
                        return examples
                lines = [part]
    bar.close()
    return examples


def encode_split(examples, path):
    ids = array('H')                             # 2 bytes per token, saves a lot of memory
    for t in tqdm(examples, desc=f'encoding {os.path.basename(path)}'):
        ids.extend(tok.encode(t))
        ids.append(tok.eot)
    with open(path, 'wb') as f:
        ids.tofile(f)
    print(path, len(ids), 'tokens')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    train = read_examples('train', N_TRAIN)
    val = read_examples('validation', N_VAL)
    print(len(train), 'train examples,', len(val), 'validation examples')
    print('--- first example ---\n' + train[0] + '\n---------------------')

    tok = BPE()
    tok.train('\n'.join(train[:TOK_EXAMPLES]), VOCAB)
    tok.save(os.path.join(OUT, 'tokenizer.json'))
    print('tokenizer ready, vocab size', tok.vocab_size)

    encode_split(train, os.path.join(OUT, 'train.bin'))
    encode_split(val, os.path.join(OUT, 'val.bin'))

    # keep the validation examples as text too: eval_v2.py uses their headers as test prompts
    with open(os.path.join(OUT, 'val_examples.json'), 'w', encoding='utf-8') as f:
        json.dump(val, f)
    with open(os.path.join(OUT, 'sample.txt'), 'w', encoding='utf-8') as f:
        f.write('\n\n=====\n\n'.join(train[:20]))
    print('done: files are in', OUT)
