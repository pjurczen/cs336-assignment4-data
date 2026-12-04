import argparse
from functools import cache

import fasttext
import tldextract
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.common import get_shared_assets_path
from cs336_data.extraction import extract_text_from_html_bytes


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
            url = record.headers.get("WARC-Target-URI")
            domain = tldextract.extract(url).top_domain_under_public_suffix  # 'bbc.co.uk'       (registered domain)
            print(f"Domain: {domain}\n")

            print("Content:")
            content = extract_text_from_html_bytes(record.reader.read())
            print(content)
            print()
            print(f"Not safe for work: {detect_nfsw_content(content)}")
            print(f"Toxic: {detect_toxic_content(content)}")
            print("\n----------------------------------------\n")
            i += 1
            if i == args.n:
                break
