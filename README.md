# CS336 Spring 2026, Assignment 4: Data

**A data-filtering pipeline that turns 2,500 Common Crawl WET files into 2.6B tokens of training data. A 430M-parameter
language model trained on it reaches validation loss 3.101 on the C4 100 domains benchmark.**

[Learning curve on Weights & Biases](https://forge.coreweave.com/wandb/pjurczen-education/cs336-assignment4-data/runs/b9f9381c9124?panelDisplayName=eval_loss&panelSectionName=Charts)

This is my self-study of Stanford's [CS336](https://cs336.stanford.edu).

Implemented during progressing through the course:

- **The filtering primitives** in [`cs336_data/`](./cs336_data): HTML-to-text extraction, fastText language
  identification, PII masking (emails, phone numbers, IP addresses), NSFW and toxicity classifiers, the Gopher quality
  rules, exact line deduplication, and MinHash + LSH deduplication with vectorized signatures and union-find clustering.
- **Two quality classifiers** (fastText): one trained on pages referenced from Wikipedia vs. random Common Crawl, and
  the one used for the final data, trained on the C4 validation documents vs. English Common Crawl
- (validation accuracy 0.862).
- **A parallel pipeline on Modal**: per-document filtering of all files on up to 128 containers, deduplication in 4
  shards, selection of the highest-scoring documents up to a token budget, and tokenization.
- **Resumable training**: the course's training code, extended with checkpoints and automatic resuming
- and Weights & Biases logging.

The handout's problems are written up in [`assignment_4_answers.md`](./assignment_4_answers.md).

## Filtering

| Step                                       | Documents left | Share of all discarded |
|--------------------------------------------|---------------:|-----------------------:|
| English documents read                     |     15,923,174 |                        |
| C4 line rules (no navigation, boilerplate) |     11,094,775 |                  36.0% |
| Language identification                    |     10,902,948 |                   1.4% |
| NSFW classifier                            |     10,803,179 |                   0.7% |
| Toxicity classifier                        |     10,558,728 |                   1.8% |
| Gopher quality rules                       |      9,188,282 |                  10.2% |
| MinHash + LSH (near-duplicate documents)   |      8,201,898 |                   7.3% |
| Exact line deduplication                   |      7,217,576 |                   7.3% |
| **Selection by C4 classifier score**       |  **2,492,490** |              **35.2%** |

The selection keeps the highest-scoring documents until the token budget (2.5B) is reached, so the 8.6B training tokens
cover the data about 3.3 times. The final dataset has 2.49M documents (15.7%) and 2,601,787,518 tokens. Filtering took
28 minutes, deduplication about 2 h 25 min and the selection under a minute.

## Training

| Model                                                 | Training                                    | Hardware, time      | Validation loss |
|-------------------------------------------------------|---------------------------------------------|---------------------|-----------------|
| 430M parameters: 24 layers, d_model 1024, context 512 | 16,384 steps × 524,288 tokens = 8.6B tokens | 8× B200, 2 h 14 min | **3.101**       |

The validation loss falls from 3.58 at step 2,000 to 3.10 at the end, still decreasing slightly, with no sign of
overfitting after 3.3 epochs and would result in top 1 position on
course [leaderboard](https://github.com/stanford-cs336/assignment4-data-leaderboard).

## Scripts

- [`scripts/build_c4_dataset.py`](./scripts/build_c4_dataset.py),
  [`scripts/train_quality_classifier.py`](./scripts/train_quality_classifier.py): training data for the C4 classifier,
  and training it
- [`scripts/filter_wet_files.py`](./scripts/filter_wet_files.py): per-document filters and scores, one Modal container
  per file
- [`scripts/select_train_data.py`](./scripts/select_train_data.py): deduplication and selection by score up to the
  token budget
- [`scripts/tokenize_data.py`](./scripts/tokenize_data.py): GPT-2 tokenization into the training `.bin`
- [`scripts/train.py`](./scripts/train.py): training on 8 B200 GPUs, with resuming

<details>
<summary>The original assignment README</summary>

For a full description of the assignment, see the assignment handout at
[cs336_assignment4_data.pdf](./cs336_assignment4_data.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

### Setup

This directory is organized as follows:

- [`./cs336_basics`](./cs336_basics): This module contains the staff
  implementation of the language model from assignment 1. You will use this training code
  to train an LM on your filtered data. You should not modify the training logic, since
  your leaderboard submission must use it exactly.
- [`./cs336_data`](./cs336_data): This folder is basically empty! This is the
  module where you will implement code to filter and process the data.

Visually, it should look something like:

``` sh
.
├── cs336_basics  # A python module named cs336_basics
│   └── ... an optimized training implementation ...
├── cs336_data  # TODO(you): code that you'll write for assignment 4
│   ├── __init__.py
│   └── ... TODO(you): any other files or folders you need for assignment 4 ...
├── README.md
├── pyproject.toml
└── ... TODO(you): other files or folders you need for assignment 4 ...
```

As in previous assignments, we use `uv` to manage dependencies.

### Downloading data

#### For students

Data is available at `/shared-data`, such as `uv run modal shell ./scripts/download_data.py::main --cmd "ls -l /shared-data"`

To only download the files needed for running offline, run `uv run scripts/download_data.py --offline-only`.
To download all data for the students, run `uv run modal run scripts/download_data.py`

#### For non-students

To only download the files needed for running offline, run `uv run scripts/download_data.py --offline-only`.

Implement the method `is_english` in [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) before downloading the full non-offline data.

##### Modal

Remove `environment_name` from `shared_data_volume` in [`./cs336_data/modal_utils.py`](./cs336_data/modal_utils.py)

```python
uv run modal run scripts/download_data.py
```

##### Non-modal

Change the path in [`./cs336_data/common.py`](./cs336_data/common.py) and run `uv run scripts/download_data.py`.

Consider changing `n_files` for `EnglishWetFiles` in [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) if you want to download less than 2.5k WET files.

### Training on Modal

The Modal entrypoint in [`./scripts/train.py`](./scripts/train.py) contains the full training config; pass the path to your GPT-2-tokenized training data with `--train-bin`.

The final training run uses 8 B200 GPUs:

```sh
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin
```

### Submitting

To submit, run `./test_and_make_submission.sh` . This script will install your
code's dependencies, run tests, and create a zip with the output. We
should be able to unzip your submitted tarball and run
`./test_and_make_submission.sh` to verify your test results.

</details>
