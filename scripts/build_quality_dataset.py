"""Build data/quality.train and data/quality.valid for the quality classifier.

Example:
    uv run python scripts/build_quality_dataset.py \
        --positive data/positives.warc.gz \
        --negative local-shared-data/CC/example.warc.gz
"""

import argparse
import random

from tqdm import tqdm

from cs336_data.classifier import clasify_toxic_speech, classify_nsfw
from cs336_data.language import identify_language
from cs336_data.quality import gopher_quality_filter
from cs336_data.warc import Page, iter_pages


def passes_basic_filters(page: Page) -> bool:
    if page.status != 200 or "html" not in (page.content_type or "") or not page.text:
        return False

    label, conf = identify_language(page.text)
    if label != "en" or conf < 0.80:
        return False

    label, conf = classify_nsfw(page.text)
    if label == "nsfw" or conf < 0.99:
        return False

    label, conf = clasify_toxic_speech(page.text)
    if label == "toxic" or conf < 0.99:
        return False

    return gopher_quality_filter(page.text)


def build_examples(source: str, label: str) -> list[str]:
    examples = []
    for page in tqdm(iter_pages(source), desc=label):
        if passes_basic_filters(page):
            examples.append(f"__label__{label} {' '.join(page.text.split())}")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive", required=True, help="WARC with Wikipedia-referenced pages")
    parser.add_argument("--negative", required=True, help="WARC with random Common Crawl pages")
    args = parser.parse_args()

    positives = build_examples(args.positive, "high")
    negatives = build_examples(args.negative, "low")

    # Same number of examples per class.
    rng = random.Random(0)
    n = min(len(positives), len(negatives))
    examples = rng.sample(positives, n) + rng.sample(negatives, n)
    rng.shuffle(examples)

    n_valid = len(examples) // 10
    valid, train = examples[:n_valid], examples[n_valid:]

    for path, lines in [("data/quality.train", train), ("data/quality.valid", valid)]:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} examples to {path}")


if __name__ == "__main__":
    main()
