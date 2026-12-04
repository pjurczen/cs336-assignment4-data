from functools import cache

import fasttext

from cs336_data.common import get_shared_assets_path


@cache
def _get_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/lid.176.bin")


def identify_language(text: str) -> tuple[str, float]:  # tuple[identifier, confidence]
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_model().predict(collapsed)
    label = labels[0].removeprefix('__label__')
    confidence = confidences[0]
    return label, confidence
