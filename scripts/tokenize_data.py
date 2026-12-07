"""Tokenize the selected documents into a uint16 .bin for training (the handout's code, adapted to our data).

    uv run modal run scripts/tokenize_data.py      # data/selected.parquet -> data/train.bin on the data volume
"""

import multiprocessing

import numpy as np
import polars as pl
from tqdm import tqdm
from transformers import AutoTokenizer

from cs336_data.modal_utils import VOLUME_MOUNTS, app, build_image, data_volume

tokenizer = AutoTokenizer.from_pretrained("gpt2")
BATCH_SIZE = 10_000  # documents read and tokenized at a time, so the whole dataset is never in memory


def tokenize_line_and_add_eos(line):
    return tokenizer.encode(line) + [tokenizer.eos_token_id]


def tokenize(input_path, output_path, num_workers):
    n_lines = pl.scan_parquet(input_path).select(pl.len()).collect().item()
    n_tokens = 0

    pool = multiprocessing.Pool(num_workers)
    with open(output_path, "wb") as f:
        batches = pl.scan_parquet(input_path).select("text").collect_batches(chunk_size=BATCH_SIZE)
        for batch in tqdm(batches, total=-(-n_lines // BATCH_SIZE), desc="Tokenizing batches"):
            lines = batch["text"].to_list()  # one document per row (not readlines(): documents contain newlines)
            results = pool.imap(tokenize_line_and_add_eos, lines, chunksize=100)
            # Flatten the list of ids and write this batch right away
            ids = [token_id for sublist in results for token_id in sublist]
            np.array(ids, dtype=np.uint16).tofile(f)
            n_tokens += len(ids)
    pool.close()
    pool.join()

    print(f"Tokenized and encoded {input_path} into {n_tokens} tokens")
    return n_tokens


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=60 * 60 * 12, cpu=16.0, memory=16 * 1024)
def tokenize_on_modal(input_path: str, output_path: str) -> int:
    n_tokens = tokenize(input_path, output_path, num_workers=16)
    data_volume.commit()
    return n_tokens


@app.local_entrypoint()
def main(input_path: str = "data/selected.parquet", output_path: str = "data/train.bin"):
    print(f"{tokenize_on_modal.remote(input_path, output_path):,} tokens written to {output_path}")
