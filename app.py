import re
import torch
import gradio as gr
from ftfy import fix_text
from generate import generate, load
from story_format import build_prompt

# load the trained v2 model once, when the app starts (its tokenizer is inside the file)
model, tok, _ = load('ckpt_v2.pt')

LENGTHS = {'Short': 150, 'Medium': 250, 'Long': 380}     # new tokens; the model sees 512 in total
FEATURES = {'Dialogue': 'Dialogue', 'Sad ending': 'BadEnding', 'Moral lesson': 'MoralValue',
            'Plot twist': 'Twist', 'Foreshadowing': 'Foreshadowing', 'Conflict': 'Conflict'}


def trim_to_sentence(text, keep_from):
    """If the story was cut off by the length limit, end it at the last full sentence."""
    cut = max(text.rfind(c) for c in '.!?')
    if cut < keep_from:
        return text
    end = cut + 1
    if end < len(text) and text[end] == '"':        # keep a closing quotation mark
        end += 1
    return text[:end]


def write_story(summary, words, features, start, length, creativity):
    summary = (summary or '').strip()[:300]
    words = ', '.join(w for w in re.split(r'[,\s]+', (words or '').lower()) if w)
    features = ', '.join(FEATURES[f] for f in (features or []))
    start = (start or '').strip()[:300]
    start = start[:1].upper() + start[1:]          # stories start with a capital
    prompt = build_prompt(words, features, summary, start)

    ids = tok.encode(prompt)
    out = generate(model, torch.tensor([ids]), max_new=LENGTHS[length],
                   temperature=float(creativity), top_k=40)
    new = out[0].tolist()[len(ids):]
    finished = tok.eot in new                        # the model ended the story itself
    if finished:
        new = new[:new.index(tok.eot)]
    text = fix_text(tok.decode(ids + new))
    story = text.split('Story:', 1)[1].strip()      # show only the story, not the headers
    if not finished:
        story = trim_to_sentence(story, keep_from=len(start))
    return story


with gr.Blocks(title='Story Writer v2') as demo:
    gr.Markdown('# Story Writer v2\nSay what the story should be about, and the AI writes it. '
                'Every box is optional.')
    summary = gr.Textbox(label='What happens in the story?', lines=2, max_length=300,
                         value='A girl and her dog find a lost ball under a big tree.')
    words = gr.Textbox(label='Words to use (up to 3, separated by commas)', value='tree, ball, happy')
    features = gr.CheckboxGroup(list(FEATURES), label='Story features', value=['Dialogue'])
    start = gr.Textbox(label='First words of the story (optional)', max_length=300)
    button = gr.Button('Write my story', variant='primary')
    story = gr.Textbox(label='Your story', lines=14, interactive=False)

    gr.Examples([['Tom is scared of the dark, but his sister helps him.', 'lamp, brave, night', ['Dialogue'], ''],
                 ['A cat wants to fly like a bird.', 'jump, sky, sad', ['Sad ending'], ''],
                 ['', 'cake, share, friend', ['Moral lesson'], 'Once upon a time']],
                inputs=[summary, words, features, start], label='Try an example')

    with gr.Accordion('Options', open=False):
        length = gr.Radio(list(LENGTHS), value='Medium', label='Story length')
        creativity = gr.Slider(0.3, 1.3, value=0.8, step=0.1,
                               label='Creativity (left: careful, right: wild)')

    with gr.Accordion('How this was made', open=False):
        gr.Markdown(
            'A 27M-parameter GPT language model written from scratch in PyTorch: own BPE '
            'tokenizer, multi-head causal attention, training loop and KV-cache inference. '
            'Trained on TinyStories-Instruct, where every story comes with a summary, words '
            'and features, so it learned to follow them. It is small, so it still makes mistakes.')

    inputs = [summary, words, features, start, length, creativity]
    button.click(write_story, inputs, story)

if __name__ == '__main__':
    demo.launch()
