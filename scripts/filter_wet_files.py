"""Run the filter pipeline over the English WET files: one Parquet file per input, plus stats.json.

    uv run modal run scripts/filter_wet_files.py --limit 2     # on Modal: one container per file
    uv run python scripts/filter_wet_files.py --limit 2        # locally: a few processes
"""

import argparse
import concurrent.futures
import json
import os
from collections import Counter

from tqdm import tqdm

from cs336_data.modal_utils import VOLUME_MOUNTS, app, build_image
from cs336_data.pipeline import process_single_wet_file, report
from cs336_data.wet_files import EnglishWetFiles

LOCAL_WORKERS = 5  # each process loads ~2.5 GB of fastText models


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60 * 12)
def list_wet_files() -> list[str]:
    # Runs on Modal, so the paths point into the Modal volume.
    return [str(p) for p in EnglishWetFiles().load_or_create()]


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60, memory=4096, cpu=1.0, max_containers=128)
def process_on_modal(input_path: str, output_path: str) -> Counter:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    return process_single_wet_file(input_path, output_path)


def output_paths(output_dir: str, n: int) -> list[str]:
    return [os.path.join(output_dir, f"{i:05d}.parquet") for i in range(n)]


def finish(total: Counter, output_dir: str) -> None:
    report(total)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "stats.json"), "w") as f:
        json.dump(total, f, indent=2)


@app.local_entrypoint()
def modal_main(output_dir: str = "data/filtered", limit: int = 0):
    inputs = list_wet_files.remote()
    if limit:
        inputs = inputs[:limit]

    total = Counter()
    jobs = zip(inputs, output_paths(output_dir, len(inputs)))
    for counter in tqdm(process_on_modal.starmap(jobs), total=len(inputs)):
        total += counter
    finish(total, output_dir)


def local_main(output_dir: str, limit: int) -> None:
    inputs = [str(p) for p in EnglishWetFiles().load_or_create()]
    if limit:
        inputs = inputs[:limit]
    os.makedirs(output_dir, exist_ok=True)

    total = Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(LOCAL_WORKERS, len(inputs))) as executor:
        futures = [executor.submit(process_single_wet_file, i, o) for i, o in
                   zip(inputs, output_paths(output_dir, len(inputs)))]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            total += future.result()
    finish(total, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/filtered", help="where the Parquet files and stats.json go")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N files (0 = all)")
    args = parser.parse_args()
    local_main(args.output_dir, args.limit)
