import argparse
from itertools import islice

from cs336_data.classifier import clasify_toxic_speech, classify_nsfw
from cs336_data.language import identify_languages
from cs336_data.masking import mask_text
from cs336_data.quality import gopher_quality_filter
from cs336_data.warc import iter_pages

CHECKS = {
    "lang": lambda text: identify_languages(text, k=5),
    "mask": mask_text,
    "nsfw": classify_nsfw,
    "toxic": clasify_toxic_speech,
    "gopher": gopher_quality_filter,
}


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--path", required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--checks", nargs="+", choices=CHECKS, default=list(CHECKS))
    parser.add_argument("--no-content", action="store_true", help="don't print the page text")
    args = parser.parse_args()

    for page in islice(iter_pages(args.path), args.n):
        print(f"URL: {page.url}  ({page.domain}, {page.content_type})\n")
        for name in args.checks:
            print(f"{name}: {CHECKS[name](page.text)}")
        print()
        if not args.no_content:
            print(page.text, "\n")
        print("\n" + "-" * 40 + "\n")


if __name__ == "__main__":
    main()
