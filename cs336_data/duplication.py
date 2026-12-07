import os
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping
from itertools import combinations
from pathlib import Path

import mmh3
import numpy as np
from nltk.util import ngrams

from cs336_data.union import UnionFind

P = 2 ** 31 - 1  # a big prime number


# --- Exact line deduplication -----------------------------------------------------------------------------------

def _line_hash(line: str) -> int:
    # Stable across processes (Python's hash() of a str is not), so counts from parallel workers can be added up.
    return mmh3.hash64(line)[0]


def count_lines(texts: Iterable[str]) -> Counter:
    """How often each line occurs (by hash). Counters of different chunks can be added together."""
    return Counter(_line_hash(line) for text in texts for line in text.splitlines(keepends=True))


def drop_repeated_lines(text: str, counts: Counter) -> str:
    """Keep only the lines that occur exactly once overall."""
    return "".join(line for line in text.splitlines(keepends=True) if counts[_line_hash(line)] == 1)


def remove_repeated_lines(texts: list[str]) -> list[str]:
    counts = count_lines(texts)
    return [drop_repeated_lines(text, counts) for text in texts]


def exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike) -> None:
    texts = [Path(path).read_text() for path in input_files]

    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path, text in zip(input_files, remove_repeated_lines(texts)):
        (output_dir / Path(path).name).write_text(text)


# --- MinHash + LSH deduplication --------------------------------------------------------------------------------

def ngram_set(text: str, n: int) -> set[str]:
    """Word n-grams of the normalized text (the whole text as one n-gram if it has fewer than n words)."""
    words = _normalize(text).split()
    return {" ".join(gram) for gram in ngrams(words, n)} or {" ".join(words)}


def hash_functions(num_hashes: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The (mult, add) pairs of h_i(x) = (mult_i * x + add_i) mod P. Every document must use the same ones."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, P, size=num_hashes, dtype=np.int64), rng.integers(0, P, size=num_hashes, dtype=np.int64)


def signature(ngrams_of_doc: set[str], mult: np.ndarray, add: np.ndarray) -> np.ndarray:
    """MinHash signature: for each hash function, the smallest hash of the document's n-grams."""
    h = np.array([mmh3.hash(x) for x in ngrams_of_doc], dtype=np.int64) % P
    table = (mult[:, None] * h[None, :] + add[:, None]) % P
    return table.min(axis=1)


def candidate_pairs(signatures: Mapping[Hashable, np.ndarray], num_bands: int) -> set[tuple]:
    """LSH: documents that share all values of at least one band become candidate pairs."""
    buckets = defaultdict(list)
    for key, sig in signatures.items():
        r = len(sig) // num_bands
        for i in range(num_bands):
            buckets[(i, sig[i * r: (i + 1) * r].tobytes())].append(key)  # same as tuple(...), but much smaller

    pairs = set()
    for keys in buckets.values():
        if len(keys) > 1:
            pairs.update(combinations(sorted(keys), 2))
    return pairs


def duplicate_groups(pairs: Iterable[tuple], ngram_sets: Mapping[Hashable, set[str]], threshold: float) -> list[list]:
    """Keep the candidate pairs whose true Jaccard similarity is >= threshold, then group them (A~B, B~C -> {A,B,C}).
    ngram_sets only needs entries for documents that appear in the pairs."""
    duplicates = [(a, b) for a, b in pairs if _jaccard(ngram_sets[a], ngram_sets[b]) >= threshold]

    keys = {key for pair in duplicates for key in pair}
    uf = UnionFind(list(keys))
    for a, b in duplicates:
        uf.union(a, b)

    groups = defaultdict(list)
    for key in keys:
        groups[uf.find(key)].append(key)
    return list(groups.values())


def minhash_deduplication(
        input_files: list[os.PathLike],
        num_hashes: int,
        num_bands: int,
        ngrams_n: int,
        jaccard_threshold: float,
        output_directory: os.PathLike,
) -> None:
    ngram_sets = {path: ngram_set(Path(path).read_text(), ngrams_n) for path in input_files}

    mult, add = hash_functions(num_hashes)
    signatures = {path: signature(s, mult, add) for path, s in ngram_sets.items()}

    groups = duplicate_groups(candidate_pairs(signatures, num_bands), ngram_sets, jaccard_threshold)

    dropped = set()
    for group in groups:
        kept = random.choice(group)
        dropped.update(path for path in group if path != kept)

    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    for path in input_files:
        if path not in dropped:
            shutil.copy(path, out / Path(path).name)


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize('NFD', text)
    normalized = "".join(c for c in normalized if
                         not unicodedata.combining(c))  # or in C almost identical re.sub(r"[\u0300-\u036f]", "", text)
    normalized = normalized.lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.strip()
    return normalized
