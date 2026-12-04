from functools import cache

import nltk


@cache
def _ensure_punkt() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def gopher_quality_filter(text: str) -> bool:
    _ensure_punkt()
    tokens = nltk.word_tokenize(text)
    words_count = 0
    words_length_sum = 0
    alpha_count = 0
    for tok in tokens:
        is_word = any(c.isalnum() for c in tok)
        has_letter = any(c.isalpha() for c in tok)
        if is_word:
            words_count += 1
            words_length_sum += len(tok)
        if has_letter:
            alpha_count += 1
    mean_word_length = words_length_sum / words_count if words_count else 0

    lines_ending_with_ellipsis = 0
    lines = text.splitlines()
    lines_count = 0
    for line in lines:
        line = line.rstrip()
        if not line:
            continue
        lines_count += 1
        if line.endswith(("...", "…")):
            lines_ending_with_ellipsis += 1

    if words_count < 50 or words_count > 100000:
        return False
    if mean_word_length < 3 or mean_word_length > 10:
        return False
    if lines_ending_with_ellipsis > 0.3 * lines_count:
        return False
    if alpha_count < 0.8 * len(tokens):
        return False
    return True
