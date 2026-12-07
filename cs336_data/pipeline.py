from collections import Counter

import polars as pl

from cs336_data.quality import basic_filter_reason, classify_c4, c4_clean
from cs336_data.warc import iter_wet_pages

FILTER_ORDER = ["clean", "lang", "nsfw", "toxic", "gopher"]
SCHEMA = {"text": pl.String, "p_c4": pl.Float64, "n_chars": pl.Int64, "url": pl.String}

def process_single_wet_file(input_path: str, output_path: str):
    counter = Counter()
    rows = []
    for page in iter_wet_pages(input_path):
        doc, p_c4, reason = process_document(page.text)
        counter[reason] += 1
        if reason == "kept":
            rows.append({"text": doc, "p_c4": p_c4, "n_chars": len(doc), "url": page.url})
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(output_path)
    return counter


def process_document(text: str) -> tuple[str | None, float, str]:
    cleaned: str | None = c4_clean(text)
    if not cleaned:
        return None, 0.0, "clean"
    reason = basic_filter_reason(cleaned)
    if reason:
        return None, 0.0, reason

    label, conf = classify_c4(cleaned)
    p_c4 = conf if label == "c4" else 1 - conf
    return cleaned, p_c4, "kept"


def report(counter: Counter) -> None:
    remaining = sum(counter.values())
    print(f"{'documents read':<22}{remaining:>12,}")
    for name in FILTER_ORDER:
        remaining -= counter[name]
        print(f"{'after ' + name:<22}{remaining:>12,}")
