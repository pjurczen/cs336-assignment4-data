from collections.abc import Iterator
from dataclasses import dataclass

import tldextract
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extraction import extract_text_from_html_bytes


@dataclass
class Page:
    url: str
    domain: str
    content_type: str | None
    text: str


def iter_pages(path: str) -> Iterator[Page]:
    with open(path, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            url = record.headers.get("WARC-Target-URI")
            yield Page(
                url=url,
                domain=tldextract.extract(url).top_domain_under_public_suffix,
                content_type=record.http_headers.get("Content-Type"),
                text=extract_text_from_html_bytes(record.reader.read()),
            )
