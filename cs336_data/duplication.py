import os
import random
import re
import shutil
import unicodedata
from collections import Counter
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import mmh3
import numpy as np
from nltk.util import ngrams

from cs336_data.union import UnionFind


def remove_repeated_lines(texts: list[str]) -> list[str]:
    """Exact line dedup in memory: drop every line that occurs more than once across all texts."""
    lines_counter = Counter(hash(line) for text in texts for line in text.splitlines(keepends=True))
    return [
        "".join(line for line in text.splitlines(keepends=True) if lines_counter[hash(line)] == 1)
        for text in texts
    ]


def exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike) -> None:
    texts = [Path(path).read_text() for path in input_files]

    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path, text in zip(input_files, remove_repeated_lines(texts)):
        (output_dir / Path(path).name).write_text(text)


def minhash_deduplication(
        input_files: list[os.PathLike],
        num_hashes: int,
        num_bands: int,
        ngrams_n: int,
        jaccard_threshold: float,
        output_directory: os.PathLike,
) -> None:
    P: int = 2 ** 31 - 1  # a big prime number
    k = num_hashes
    r = num_hashes // num_bands
    rng = np.random.default_rng(0)
    mult = rng.integers(1, P, size=k, dtype=np.int64)
    add = rng.integers(0, P, size=k, dtype=np.int64)

    ngrams_by_path: dict[os.PathLike, set[str]] = {}
    for path in input_files:
        with open(path) as f:
            content = f.read()
            normalized = _normalize(content)
            words = normalized.split()
            S = {" ".join(gram) for gram in ngrams(words, ngrams_n)} or {" ".join(words)}
            ngrams_by_path[path] = S

    signatures_by_path: dict[os.PathLike, list[int]] = {}
    for path, S in ngrams_by_path.items():
        signatures_by_path[path] = _signature(S, mult, add, P)

    buckets = defaultdict(list)
    for path, sig in signatures_by_path.items():
        for i in range(num_bands):
            band = tuple(sig[i * r: (i + 1) * r])
            buckets[(i, band)].append(path)

    candidate_pairs = set()
    for paths in buckets.values():
        if len(paths) > 1:
            for p1, p2 in combinations(sorted(paths), 2):
                candidate_pairs.add((p1, p2))

    duplicate_pairs = set()
    for p1, p2 in candidate_pairs:
        S1, S2 = ngrams_by_path[p1], ngrams_by_path[p2]
        jaccard = len(S1 & S2) / len(S1 | S2)
        if jaccard >= jaccard_threshold:
            duplicate_pairs.add((p1, p2))

    paths = set()
    for p1, p2 in duplicate_pairs:
        paths.add(p1)
        paths.add(p2)

    uf = UnionFind(list(paths))
    for p1, p2 in duplicate_pairs:
        uf.union(p1, p2)

    clusters = defaultdict(list)
    for p in paths:
        clusters[uf.find(p)].append(p)

    output_documents = []
    for docs in clusters.values():
        output_documents.append(random.choice(docs))

    for d in input_files:
        if d not in paths:
            output_documents.append(d)

    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    for d in output_documents:
        shutil.copy(d, out / Path(d).name)


def _signature(S: set[os.PathLike], mult: np.ndarray, add: np.ndarray, P: int) -> list[int]:
    h = np.array([mmh3.hash(str(x)) for x in S], dtype=np.int64) % P
    table = (mult[:, None] * h[None, :] + add[:, None]) % P
    return table.min(axis=1)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize('NFD', text)
    normalized = "".join(c for c in normalized if
                         not unicodedata.combining(c))  # or in C almost identical re.sub(r"[\u0300-\u036f]", "", text)
    normalized = normalized.lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.strip()
    return normalized
