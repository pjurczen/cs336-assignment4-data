import re
from functools import cache

import fasttext
import nltk

from cs336_data.classifier import clasify_toxic_speech, classify_nsfw
from cs336_data.common import get_shared_assets_path
from cs336_data.language import identify_language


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


# C4's line cleaning (T5 paper, Raffel et al. 2020), minus its bad-words page filter.
C4_END_MARKS = (".", "!", "?", '"', "”")
C4_POLICY_SUBSTRINGS = (
    "terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies")
C4_CITATION = re.compile(r"\[\d*\]|\[edit\]|\[citation needed\]")
# Not a C4 line rule: site footers. C4 lost them through corpus-wide dedup (many pages per site), a small sample can't.
FOOTER_SUBSTRINGS = ("©", "copyright", "all rights reserved")


def c4_clean(text: str) -> str | None:
    """Keep only sentence-like lines, like C4 did. Returns None if the whole page should be dropped."""
    lines = []
    for line in text.splitlines():
        line = C4_CITATION.sub("", line).strip()
        lower = line.lower()
        if "lorem ipsum" in lower or "{" in line:
            return None
        if (
                len(line.split()) < 3
                or not line.endswith(C4_END_MARKS)
                or "javascript" in lower
                or any(s in lower for s in C4_POLICY_SUBSTRINGS)
                or any(s in lower for s in FOOTER_SUBSTRINGS)
        ):
            continue
        lines.append(line)

    cleaned = "\n".join(lines)
    _ensure_punkt()
    if len(nltk.sent_tokenize(cleaned)) < 5:
        return None
    return cleaned


def basic_filter_reason(text: str) -> str | None:
    """None if the text is English, not NSFW, not toxic and passes Gopher; otherwise the first filter that rejected it."""
    label, conf = identify_language(text)
    if label != "en" or conf < 0.80:
        return "lang"

    label, conf = classify_nsfw(text)
    if label == "nsfw" or conf < 0.99:
        return "nsfw"

    label, conf = clasify_toxic_speech(text)
    if label == "toxic" or conf < 0.99:
        return "toxic"

    if not gopher_quality_filter(text):
        return "gopher"

    return None


def passes_basic_filters(text: str) -> bool:
    return basic_filter_reason(text) is None


@cache
def _get_quality_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/quality_classifier.bin")


def classify_quality(text: str) -> tuple[str, float]:
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_quality_model().predict(collapsed)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned[0], confidences[0]


@cache
def _get_c4_quality_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/c4_classifier.bin")


def classify_c4(text: str) -> tuple[str, float]:
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_c4_quality_model().predict(collapsed)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned[0], confidences[0]
