from functools import cache

import fasttext

from cs336_data.common import get_shared_assets_path


@cache
def _get_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/lid.176.bin")


def identify_language(text: str) -> tuple[str, float]:  # tuple[identifier, confidence]
    labels, confidences = identify_languages(text)
    return labels[0], confidences[0]


def identify_english(text: str) -> bool:
    label, confidence = identify_language(text)
    return label == 'en' and confidence >= 0.7


def identify_languages(text: str, k: int = 1) -> tuple[list[str], list[float]]:
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_model().predict(collapsed, k=k)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned, confidences
