"""Build the language-modeling data from the filtered Parquet files: dedup -> select by token budget.
Writes the selected documents (text, p_c4, n_chars, url) as Parquet, plus <output>.stats.json with counts per step.

    uv run modal run scripts/build_train_data.py --token-budget 3000000000     # on Modal (where data/filtered lives)
    uv run python scripts/build_train_data.py --token-budget 1000000           # locally, e.g. on a --limit 2 test run
"""

import argparse
import json
from pathlib import Path

import polars as pl

from cs336_data.duplication import hash_functions, ngram_set, signature, candidate_pairs, duplicate_groups, count_lines, \
    drop_repeated_lines
from cs336_data.modal_utils import VOLUME_MOUNTS, app, build_image
from cs336_data.quality import c4_clean

# MinHash settings
NUM_HASHES = 100
NUM_BANDS = 10
NGRAMS = 5
JACCARD_THRESHOLD = 0.8

CHARS_PER_TOKEN = 4  # rough estimate, only used to pick documents for the budget


def _counts(df: pl.DataFrame) -> dict:
    return {"documents": len(df), "chars": int(df["n_chars"].sum() or 0)}


def build_train_data(input_dir: str, output: str, token_budget: int) -> None:
    stats = {}

    # 1. load all {input_dir}/*.parquet (text, p_c4, url)
    df = pl.read_parquet(f"{input_dir}/*.parquet", columns=["text", "p_c4", "n_chars", "url"])
    stats["loaded"] = _counts(df)

    # 2. MinHash: ngram_set -> signature -> candidate_pairs -> duplicate_groups; keep the highest p_c4 per group
    texts = df["text"].to_list()
    scores = df["p_c4"].to_list()

    mult, add = hash_functions(NUM_HASHES)  # the same hash functions for all documents
    # n-gram sets are built per document and thrown away right after; only the signatures are kept
    signatures = {i: signature(ngram_set(text, NGRAMS), mult, add) for i, text in enumerate(texts)}

    pairs = candidate_pairs(signatures, NUM_BANDS)  # pairs sharing at least one band
    candidates = {i for pair in pairs for i in pair}
    ngram_sets = {i: ngram_set(texts[i], NGRAMS) for i in candidates}  # n-grams only for candidates
    groups = duplicate_groups(pairs, ngram_sets, JACCARD_THRESHOLD)  # true Jaccard >= threshold, grouped

    drop = set()
    for group in groups:
        best = max(group, key=lambda i: scores[i])  # keep the highest p_c4 in the group
        drop.update(i for i in group if i != best)

    df = df.with_row_index("i").filter(~pl.col("i").is_in(list(drop))).drop("i")
    stats["after_minhash"] = _counts(df)

    # 3. line dedup: count_lines -> drop_repeated_lines -> c4_clean again; recompute n_chars
    texts = [t + "\n" for t in df["text"].to_list()]  # 1. add "\n" to each text, BEFORE counting
    lines_counts = count_lines(texts)  # 2. count lines
    new_texts = [drop_repeated_lines(t, lines_counts) for t in texts]  # 3. drop repeated lines (your loop)
    new_texts = [c4_clean(t) for t in new_texts]  # 4. re-check: None if < 5 sentences left

    df = df.with_columns(pl.Series("text", new_texts))  # 5. put the texts back
    df = df.filter(pl.col("text").is_not_null())  # 6. remove pages that became None
    df = df.with_columns(pl.col("text").str.len_chars().alias("n_chars"))  # 7. recompute the length
    stats["after_line_dedup"] = _counts(df)

    # 4. select by budget: sort by p_c4, keep documents until ~token_budget tokens
    df = df.sort("p_c4", descending=True)  # best documents first
    df = df.with_columns((pl.col("n_chars").cum_sum() / CHARS_PER_TOKEN).alias("cum_tokens"))  # running total of tokens
    selected = df.filter(pl.col("cum_tokens") <= token_budget)  # everything up to the budget
    stats["selected"] = _counts(selected)
    stats["selected"]["lowest_p_c4"] = selected["p_c4"].min()
    selected.drop("cum_tokens").write_parquet(output)

    # 5. report how many documents / characters are left after each step
    for step, counts in stats.items():
        print(f"{step:<18}{counts['documents']:>12,} documents{counts['chars']:>18,} chars")
    with open(Path(output).with_suffix(".stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60 * 12, memory=64 * 1024)
def build_on_modal(input_dir: str, output: str, token_budget: int) -> None:
    build_train_data(input_dir, output, token_budget)


@app.local_entrypoint()
def modal_main(input_dir: str = "data/filtered", output: str = "data/selected.parquet",
               token_budget: int = 3_000_000_000):
    build_on_modal.remote(input_dir, output, token_budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/filtered", help="Parquet files written by filter_wet_files.py")
    parser.add_argument("--output", default="data/selected.parquet", help="where to write the selected documents")
    parser.add_argument("--token-budget", type=int, default=3_000_000_000, help="unique tokens to keep")
    args = parser.parse_args()
    build_train_data(args.input_dir, args.output, args.token_budget)
