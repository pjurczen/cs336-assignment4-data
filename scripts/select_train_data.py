"""Build the language-modeling data from the filtered Parquet files: dedup (per shard, in parallel) -> select by budget.
Writes the selected documents (text, p_c4, n_chars, url) as Parquet, plus <output>.stats.json with counts per step.

    uv run modal run scripts/select_train_data.py --token-budget 3000000000 --num-shards 4   # on Modal
    uv run python scripts/select_train_data.py --token-budget 1000000 --num-shards 1         # locally, on a small test run

Deduplication only finds duplicates within a shard, so use as few shards as fit in a container's memory.
"""

import argparse
import json
from pathlib import Path

import polars as pl

from cs336_data.duplication import hash_functions, ngram_set, signature, candidate_pairs, duplicate_groups, count_lines, \
    drop_repeated_lines
from cs336_data.modal_utils import VOLUME_MOUNTS, app, build_image, data_volume
from cs336_data.quality import c4_clean

# MinHash settings
NUM_HASHES = 100
NUM_BANDS = 10
NGRAMS = 5
JACCARD_THRESHOLD = 0.8

CHARS_PER_TOKEN = 4.7  # measured with the GPT-2 tokenizer on a filtered file (61.97M chars -> 13.16M tokens)
DEDUPED_DIR = "data/deduped"


def _counts(df: pl.DataFrame) -> dict:
    # Int64: str.len_chars() gives UInt32, whose sum wraps around above ~4.29B
    return {"documents": len(df), "chars": int(df["n_chars"].cast(pl.Int64).sum() or 0)}


def dedup_shard(files: list[str], output_path: str) -> dict:
    """Steps 1-3 on one shard of files: load -> MinHash -> line dedup. Writes the deduplicated documents."""
    stats = {}

    # 1. load the shard's files (text, p_c4, n_chars, url)
    df = pl.read_parquet(files, columns=["text", "p_c4", "n_chars", "url"])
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
    texts = [t + "\n" for t in df["text"].to_list()]  # add "\n" to each text, BEFORE counting
    lines_counts = count_lines(texts)
    new_texts = [drop_repeated_lines(t, lines_counts) for t in texts]
    new_texts = [c4_clean(t) for t in new_texts]  # re-check: None if < 5 sentences left

    df = df.with_columns(pl.Series("text", new_texts))
    df = df.filter(pl.col("text").is_not_null())
    df = df.with_columns(
        pl.col("text").str.len_chars().cast(pl.Int64).alias("n_chars"))  # UInt32 would overflow in sums
    stats["after_line_dedup"] = _counts(df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return stats


def select(shard_paths: list[str], output: str, token_budget: int) -> dict:
    """Step 4 over all shards: keep the highest-p_c4 documents up to ~token_budget tokens.
    Returns the counts of all deduplicated documents and of the selected ones."""
    # find the threshold from the scores only (no text in memory)
    scores = (
        pl.scan_parquet(shard_paths)
        .select("p_c4", pl.col("n_chars").cast(pl.Int64))  # Int64: older shard files store UInt32, which overflows
        .sort("p_c4", descending=True)  # best documents first
        .with_columns((pl.col("n_chars").cum_sum() / CHARS_PER_TOKEN).alias("cum_tokens"))  # running total of tokens
        .collect()
    )
    within_budget = scores.filter(pl.col("cum_tokens") <= token_budget)
    threshold = within_budget["p_c4"].min() if len(within_budget) else float("inf")

    # stream the selected documents into the output file
    pl.scan_parquet(shard_paths).filter(pl.col("p_c4") >= threshold).sink_parquet(output)

    selected = _counts(scores.filter(pl.col("p_c4") >= threshold))
    selected["lowest_p_c4"] = threshold
    return {"after_line_dedup": _counts(scores), "selected": selected}


def split_into_shards(files: list[str], num_shards: int) -> list[list[str]]:
    return [shard for shard in (files[i::num_shards] for i in range(num_shards)) if shard]


def add_up(all_stats) -> dict:
    """Sum the per-shard counts step by step."""
    total = {}
    for stats in all_stats:
        for step, counts in stats.items():
            step_total = total.setdefault(step, {"documents": 0, "chars": 0})
            step_total["documents"] += counts["documents"]
            step_total["chars"] += counts["chars"]
    return total


def report(stats: dict, output: str) -> None:
    """Print how many documents / characters are left after each step, and save it next to the output."""
    for step, counts in stats.items():
        print(f"{step:<18}{counts['documents']:>12,} documents{counts['chars']:>18,} chars")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(Path(output).with_suffix(".stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


# --- Modal ------------------------------------------------------------------------------------------------------

@app.function(image=build_image(), volumes=VOLUME_MOUNTS)
def list_filtered_files(input_dir: str) -> list[str]:
    return sorted(str(p) for p in Path(input_dir).glob("*.parquet"))


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60 * 12, memory=64 * 1024, cpu=1.0)
def dedup_on_modal(files: list[str], output_path: str) -> dict:
    stats = dedup_shard(files, output_path)
    data_volume.commit()  # make the shard visible to select_on_modal, which runs in another container
    return stats


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60 * 12, memory=32 * 1024)
def select_on_modal(shard_paths: list[str], output: str, token_budget: int) -> dict:
    counts = select(shard_paths, output, token_budget)
    data_volume.commit()
    return counts


def previous_stats(output: str) -> dict:
    """With --reuse-shards, keep the dedup counts (loaded, after_minhash) of the run that wrote the shards."""
    path = Path(output).with_suffix(".stats.json")
    if not path.exists():
        return {}
    with open(path) as f:
        return {step: counts for step, counts in json.load(f).items() if step in ("loaded", "after_minhash")}


@app.local_entrypoint()
def modal_main(input_dir: str = "data/filtered", output: str = "data/selected.parquet",
               token_budget: int = 3_000_000_000, num_shards: int = 4, reuse_shards: bool = False):
    if reuse_shards:  # skip dedup, select from the shards already in DEDUPED_DIR
        shard_paths = list_filtered_files.remote(DEDUPED_DIR)
        stats = previous_stats(output)
    else:
        shards = split_into_shards(list_filtered_files.remote(input_dir), num_shards)
        shard_paths = [f"{DEDUPED_DIR}/shard_{i:02d}.parquet" for i in range(len(shards))]
        stats = add_up(dedup_on_modal.starmap(zip(shards, shard_paths)))

    stats.update(select_on_modal.remote(shard_paths, output, token_budget))
    report(stats, output)  # printed and saved on your machine; the data itself stays on the volume


def local_main(input_dir: str, output: str, token_budget: int, num_shards: int, reuse_shards: bool) -> None:
    if reuse_shards:
        shard_paths = sorted(str(p) for p in Path(DEDUPED_DIR).glob("*.parquet"))
        stats = previous_stats(output)
    else:
        files = sorted(str(p) for p in Path(input_dir).glob("*.parquet"))
        shards = split_into_shards(files, num_shards)
        shard_paths = [f"{DEDUPED_DIR}/shard_{i:02d}.parquet" for i in range(len(shards))]
        stats = add_up(dedup_shard(shard, path) for shard, path in zip(shards, shard_paths))

    stats.update(select(shard_paths, output, token_budget))
    report(stats, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/filtered", help="Parquet files written by filter_wet_files.py")
    parser.add_argument("--output", default="data/selected.parquet", help="where to write the selected documents")
    parser.add_argument("--token-budget", type=int, default=3_000_000_000, help="unique tokens to keep")
    parser.add_argument("--num-shards", type=int, default=1, help="dedup runs per shard; fewer shards = better dedup")
    parser.add_argument("--reuse-shards", action="store_true", help="skip dedup and select from existing shards")
    args = parser.parse_args()
    local_main(args.input_dir, args.output, args.token_budget, args.num_shards, args.reuse_shards)
