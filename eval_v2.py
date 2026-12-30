"""Does the model follow instructions? A number you can compare between v1 and v2.

Takes validation examples that have a 'Words:' line (3 words the story must use), lets the
model write a story, and counts how many of the 3 words appear in it.
  v2 gets the real headers (Words, Features, Summary).
  v1 can't read headers, so it just gets 'Once upon a time': that is the "by chance" baseline.

Run:  python eval_v2.py ckpt_v2.pt        and        python eval_v2.py ckpt.pt   (v1)
"""
import re
import sys
import json
import torch
from generate import generate, load
from story_format import build_prompt

path = sys.argv[1] if len(sys.argv) > 1 else 'ckpt_v2.pt'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, tok, version = load(path, device)
torch.manual_seed(0)

with open('data/v2/val_examples.json', encoding='utf-8') as f:
    examples = [e for e in json.load(f) if e.startswith('Words:')][:N]


def header(example, key):
    for line in example.split('\n'):
        if line.startswith(key + ':'):
            return line[len(key) + 1:].strip()
        if line == 'Story:':
            return ''
    return ''


def used(word, story):
    """Rough check that also accepts other forms: 'excite' matches 'excited', 'quit' matches 'quitting'."""
    stem = word[:-1] if len(word) > 4 and word.endswith('e') else word
    return re.search(r'\b' + re.escape(stem), story.lower()) is not None


hits = total = 0
for i, ex in enumerate(examples):
    words = [w.strip().lower() for w in header(ex, 'Words').split(',') if w.strip()]
    if version >= 2:
        prompt = build_prompt(header(ex, 'Words'), header(ex, 'Features'), header(ex, 'Summary'))
    else:
        prompt = 'Once upon a time'
    ids = tok.encode(prompt)
    room = model.cfg.block_size - len(ids)
    out = generate(model, torch.tensor([ids], device=device), max_new=min(300, room))[0].tolist()
    new = out[len(ids):]
    if tok.eot in new:
        new = new[:new.index(tok.eot)]
    story = tok.decode(new)
    hits += sum(used(w, story) for w in words)
    total += len(words)
    if i < 2:
        print(f'--- example {i + 1}: must use {words} ---\n{story.strip()[:400]}\n')

print(f'{path} (v{version}): used {hits} of {total} required words = {100 * hits / total:.0f}%')
