"""Train the fastText quality classifier on the files written by scripts/build_quality_dataset.py.

Example:
    uv run python scripts/train_quality_classifier.py
    uv run python scripts/train_quality_classifier.py --epoch 25 --word-ngrams 2 --output data/quality_classifier.bin
"""

import argparse

import fasttext


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="data/quality.train", help="training file (default: data/quality.train)")
    parser.add_argument("--valid", default="data/quality.valid", help="validation file (default: data/quality.valid)")
    parser.add_argument("--output", default="data/quality_classifier.bin",
                        help="where to save the model (default: data/quality_classifier.bin)")
    parser.add_argument("--word-ngrams", type=int, default=2, help="max word n-gram length (default: 2)")
    parser.add_argument("--epoch", type=int, default=10, help="passes over the training data (default: 10)")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate (default: 0.1)")
    parser.add_argument("--dim", type=int, default=100, help="word vector size (default: 100)")
    parser.add_argument(
        "--bucket",
        type=int,
        default=200_000,
        help="hash buckets for word n-grams; fastText's default of 2M makes a ~800 MB model (default: 200000)",
    )
    args = parser.parse_args()

    model = fasttext.train_supervised(
        input=args.train,
        wordNgrams=args.word_ngrams,
        epoch=args.epoch,
        lr=args.lr,
        dim=args.dim,
        bucket=args.bucket,
    )
    model.save_model(args.output)
    print(f"saved model to {args.output}")

    n, precision, _ = model.test(args.valid)  # with one label per line, precision@1 == recall@1 == accuracy
    print(f"\nvalidation: {n} examples, accuracy {precision:.3f}")
    for label, scores in sorted(model.test_label(args.valid).items()):
        print(
            f"  {label.removeprefix('__label__'):>5}: "
            f"precision {scores['precision']:.3f}  recall {scores['recall']:.3f}  f1 {scores['f1score']:.3f}"
        )


if __name__ == "__main__":
    main()
