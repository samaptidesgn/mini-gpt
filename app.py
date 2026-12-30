import torch
import gradio as gr
from ftfy import fix_text
from model import GPT, Config
from tokenizer import BPE
from generate import generate

# load the trained model and its matching tokenizer once, when the app starts
ck = torch.load('ckpt.pt', map_location='cpu', weights_only=False)
model = GPT(Config(**ck['cfg']))
model.load_state_dict(ck['model'])
model.eval()
tok = BPE.load('data/tokenizer.json')
assert model.cfg.vocab_size == tok.eot + 1, 'ckpt.pt and data/tokenizer.json do not match'

MAX_PROMPT = 150                                    # tokens; the model sees 256 in total
LENGTHS = {'Short': 80, 'Medium': 150, 'Long': 200}


def trim_to_sentence(text, keep_from):
    """If the story was cut off by the length limit, end it at the last full sentence."""
    cut = max(text.rfind(c) for c in '.!?')
    if cut < keep_from:
        return text
    end = cut + 1
    if end < len(text) and text[end] == '"':        # keep a closing quotation mark
        end += 1
    return text[:end]


def write_story(prompt, length, creativity):
    prompt = (prompt or '').strip()
    prompt = prompt[:1].upper() + prompt[1:]      # stories start with a capital
    ids = tok.encode(prompt)[-MAX_PROMPT:]
    if not ids:
        ids = [tok.eot]                             # empty box: start a fresh story
    out = generate(model, torch.tensor([ids]), max_new=LENGTHS[length],
                   temperature=float(creativity), top_k=40)
    new = out[0].tolist()
    finished = tok.eot in new[len(ids):]            # the model ended the story itself
    if finished:
        new = new[:len(ids) + new[len(ids):].index(tok.eot)]
    text = fix_text(tok.decode(new))                # repairs garbled quote characters
    if not finished:
        text = trim_to_sentence(text, keep_from=len(fix_text(tok.decode(ids))))
    return text


with gr.Blocks(title='Story Writer') as demo:
    gr.Markdown('# Story Writer\nType how your story begins, and the AI will continue it.')
    prompt = gr.Textbox(label='Write the first line of your story', value='Once upon a time', lines=2)
    button = gr.Button('Write my story', variant='primary')
    story = gr.Textbox(label='Your story', lines=12, interactive=False)

    gr.Examples(['Once upon a time', 'One day, a little dog', 'The princess was sad because'],
                inputs=prompt, label='Try a start')

    with gr.Accordion('Options', open=False):
        length = gr.Radio(['Short', 'Medium', 'Long'], value='Medium', label='Story length')
        creativity = gr.Slider(0.3, 1.3, value=0.8, step=0.1,
                               label='Creativity (left: careful, right: wild)')

    with gr.Accordion('How this was made', open=False):
        gr.Markdown(
            'A 12.3M-parameter GPT language model written from scratch in PyTorch: own BPE '
            'tokenizer, multi-head causal attention, training loop and KV-cache inference. '
            'Trained on TinyStories, so it writes short, simple stories. It is small, so it '
            'sometimes repeats itself or loses the plot.')

    button.click(write_story, [prompt, length, creativity], story)
    prompt.submit(write_story, [prompt, length, creativity], story)

if __name__ == '__main__':
    demo.launch()
