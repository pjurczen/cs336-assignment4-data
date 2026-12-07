"""Build data/quality.train and data/quality.valid for the quality classifier.

Example:
    uv run python scripts/build_quality_dataset.py \
        --positive data/positives.warc.gz \
        --negative local-shared-data/CC/example.warc.gz
"""

import argparse
import random

from tqdm import tqdm

from cs336_data.quality import passes_basic_filters
from cs336_data.warc import Page, iter_pages


def is_html_page(page: Page) -> bool:
    # WARC responses also include redirects, errors, PDFs, ...
    return page.status == 200 and "html" in (page.content_type or "") and bool(page.text)


def build_examples(source: str, label: str) -> list[str]:
    examples = []
    for page in tqdm(iter_pages(source), desc=label):
        if is_html_page(page) and passes_basic_filters(page.text):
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
