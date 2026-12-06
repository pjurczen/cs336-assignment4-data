import os
from collections import Counter
from pathlib import Path


def exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike) -> None:
    lines_counter = Counter()

    for path in input_files:
        with open(path) as f:
            for line in f:
                lines_counter[hash(line)] += 1

    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in input_files:
        with open(path) as f_in, open(output_dir / Path(path).name, "w") as f_out:
            for line in f_in:
                if lines_counter[hash(line)] == 1:
                    f_out.write(line)
