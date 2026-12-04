from functools import cache

import fasttext

from cs336_data.common import get_shared_assets_path


@cache
def _get_nsfw_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin")


def detect_nfsw_content(text: str) -> tuple[str, float]:  # tuple[label, confidence]
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_nsfw_model().predict(collapsed)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned[0], confidences[0]


@cache
def _get_hatespeech_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin")


def detect_toxic_content(text: str) -> tuple[str, float]:  # tuple[label, confidence]
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_hatespeech_model().predict(collapsed)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned[0], confidences[0]
