from story_format import build_prompt, to_example


def test_headers_get_fixed_order_and_random_sentence_is_dropped():
    raw = ['Random sentence: She ran home.', 'Summary: Lily finds a ball.',
           'Features: Dialogue', 'Words: ball, run, happy', 'Story: ', '',
           'Once upon a time, Lily found a ball.', 'She was happy.']
    assert to_example(raw) == ('Words: ball, run, happy\nFeatures: Dialogue\n'
                               'Summary: Lily finds a ball.\nStory:\n'
                               'Once upon a time, Lily found a ball.\nShe was happy.')


def test_story_on_same_line_and_summary_after_story():
    raw = ['Words: sand, shell, big', 'Story: Tim went to the beach.', 'He found a shell.',
           'Summary: Tim finds a big shell at the beach.']
    assert to_example(raw) == ('Words: sand, shell, big\nSummary: Tim finds a big shell at the beach.\n'
                               'Story:\nTim went to the beach.\nHe found a shell.')


def test_entry_without_story_is_skipped():
    assert to_example(['Features: Dialogue', 'Story:', '']) is None


def test_prompt_matches_training_format():
    assert build_prompt(words='a, b, c', start='Once') == 'Words: a, b, c\nStory:\nOnce'
    assert build_prompt() == 'Story:'
