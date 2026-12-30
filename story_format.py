"""The text format used by v2, in one place, so training data and the app always match.

Every training example looks like this (any header line can be missing):

    Words: quit, oak, gloomy
    Features: Dialogue
    Summary: Lily and Ben find an old oak tree ...
    Story:
    Once upon a time ...
"""

HEADERS = ('Words', 'Features', 'Summary')        # kept, always in this order
KNOWN = HEADERS + ('Random sentence',)            # 'Random sentence' is read but dropped


def build_prompt(words='', features='', summary='', start=''):
    """Build the text the model sees. `start` is the beginning of the story (can be empty)."""
    lines = []
    if words:
        lines.append('Words: ' + words)
    if features:
        lines.append('Features: ' + features)
    if summary:
        lines.append('Summary: ' + summary)
    lines.append('Story:')
    text = '\n'.join(lines)
    if start:
        text += '\n' + start
    return text


def to_example(lines):
    """Turn the lines of one raw TinyStories-Instruct entry into our format.

    The raw headers come in random order, the story can start on the 'Story:' line or the
    line after it, and sometimes the Summary comes after the story. Returns None if the
    entry has no story.
    """
    head, story, in_story = {}, [], False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('Story:'):
            in_story = True
            line = line[len('Story:'):].strip()
            if line:
                story.append(line)
            continue
        key, sep, value = line.partition(':')
        if sep and key in KNOWN:
            head[key] = value.strip()
        elif in_story:
            story.append(line)
    if not story:
        return None
    return build_prompt(head.get('Words', ''), head.get('Features', ''),
                        head.get('Summary', ''), '\n'.join(story))
