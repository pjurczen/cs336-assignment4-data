import argparse
from functools import cache

import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.common import get_shared_assets_path
from cs336_data.extraction import extract_text_from_html_bytes


@cache
def _get_model():
    return fasttext.load_model(f"{get_shared_assets_path()}/classifiers/lid.176.bin")


def identify_language(text: str) -> tuple[str, float]:  # tuple[identifier, confidence]
    labels, confidences = identify_languages(text)
    return labels[0], confidences[0]


def identify_languages(text: str, k: int = 1) -> tuple[list[str], list[float]]:
    collapsed = text.replace('\n', ' ')
    labels, confidences = _get_model().predict(collapsed, k=k)
    labels_cleaned = [l.removeprefix('__label__') for l in labels]
    return labels_cleaned, confidences


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    arg_parser.add_argument("--path", type=str)
    arg_parser.add_argument('--n', type=int, default=1)
    args = arg_parser.parse_args()
    i: int = 0
    lang_predict_count: int = 5

    with open(args.path, 'rb') as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            print(f"Content-Type: {record.http_headers.get('Content-Type', None)}\n")

            print("Content:")
            content = extract_text_from_html_bytes(record.reader.read())
            print(content)
            print()
            langs, confidences = identify_languages(content, k=lang_predict_count)
            print(f"Language: {langs[:lang_predict_count]}, Confidence: {confidences[:lang_predict_count]}")
            print()
            i += 1
            if i == args.n:
                break
