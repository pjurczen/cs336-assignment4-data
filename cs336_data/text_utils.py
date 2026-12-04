import argparse

from fastwarc import ArchiveIterator, WarcRecordType
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    enc = detect_encoding(html_bytes)
    text = html_bytes.decode(encoding=enc, errors="ignore")
    return extract_plain_text(text)


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    arg_parser.add_argument("--path", type=str)
    arg_parser.add_argument('--n', type=int, default=1)
    args = arg_parser.parse_args()
    i: int = 0

    with open('local-shared-data/CC/example.warc.gz', 'rb') as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            print(f"Content-Type: {record.http_headers.get('Content-Type', None)}")
            print("Content:")
            print(extract_text_from_html_bytes(record.reader.read()))
            i += 1
            if i == args.n:
                break
