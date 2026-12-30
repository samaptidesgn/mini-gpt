# mini-gpt: a GPT language model built from scratch

A 12.3M-parameter GPT-style language model written in PyTorch, with every
component implemented by hand: the BPE tokenizer, the transformer, the training
loop, and KV-cache inference. It is trained on TinyStories and writes short,
simple stories.

**Live demo:** _(link coming soon)_

## Sample output

Prompt: `Once there was a` (temperature 0.8, top-k 40)

> Once there was a little boy called Joe. He was three years old and loved to do
> things by himself. One day he was walking in the park when he saw something
> very strange. It was a big clock on the wall. Joe had never seen anything like
> it before!

The model gets story structure, characters and spelling right. It is small, so
it sometimes repeats itself and loses track of the plot.

## Results

| Metric | Result |
|---|---|
| Parameters | 12.3 M |
| Architecture | 6 layers, 6 heads, 384 dimensions, 256-token context |
| Data | TinyStories, 200,000 stories (45.6 M tokens) |
| Tokenizer | own BPE implementation, 4,096 pieces |
| Training | 5,000 steps, batch size 64, mixed precision, on a Colab T4 GPU |
| Validation loss / perplexity | 1.777 / 5.91 |
| Train loss / perplexity | 1.829 / 6.23 (2,000-story sample) |
| Generation speed, CPU, 200 tokens | 10 tokens/s without KV cache, 83 tokens/s with it (**8.2x faster**) |

Perplexity is measured in this project's own 4,096-piece tokens, so it can't be
compared with other models' numbers. Random guessing would score a loss of about
8.3. The validation loss is not higher than the train loss, so the model is not
memorizing its training data.

## What is implemented from scratch

- **`tokenizer.py`**: byte-level BPE (train, encode, decode, save, load)
- **`model.py`**: multi-head causal self-attention, MLP, residual blocks,
  learned position embeddings, tied input and output embeddings
- **`train.py`**: AdamW, linear warmup with cosine decay, gradient clipping,
  mixed precision on GPU, periodic validation, checkpointing
- **`generate.py`**: temperature and top-k sampling, plus a KV cache that stores
  each layer's keys and values so only the newest token is computed
- **`evaluate.py`**, **`bench_kv.py`**: loss and perplexity, and the KV cache
  benchmark (which first checks that cached and uncached output are identical)
- **`app.py`**: Gradio demo
- **`tests/`**: causal masking, KV cache correctness, initial loss

## Architecture

```
token ids
  -> token embedding + position embedding
  -> 6 x [ LayerNorm -> causal self-attention (+ residual)
           LayerNorm -> MLP (+ residual) ]
  -> LayerNorm -> output layer -> scores for the next token
```

## How to run

```bash
pip install -r requirements.txt
python prepare_data.py     # download TinyStories, train tokenizer, build data/
python train.py            # use a GPU (for example Colab); saves ckpt.pt
python generate.py         # write a story
python prepare_eval.py && python evaluate.py
python bench_kv.py         # KV cache speed test
python app.py              # local demo
python -m pytest           # tests
```

`prepare_data.py` is set to the full run (200,000 stories). The trained weights
(`ckpt.pt`) are not stored in this repository.

## What I learned

- A transformer is a small set of simple parts, and attention is the one that
  mixes information between tokens.
- The model and its tokenizer must always be kept as a matched pair.
- The KV cache gives the same output as the slow path and is much faster, and
  it matters only at generation time, not in training.

## Limitations

A 12M-parameter model trained on children's stories can only continue text in
that style. It cannot follow instructions, answer questions or reason. It learns
the patterns of stories, not their meaning: if the prompt names no character, it
often invents one, and long stories lose the plot.
