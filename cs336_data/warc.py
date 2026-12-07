from collections.abc import Iterator
from dataclasses import dataclass

import tldextract
from fastwarc.warc import ArchiveIterator, WarcRecord, WarcRecordType
from resiliparse.parse.http import iterate_http_chunks

from cs336_data.extraction import extract_text_from_html_bytes


@dataclass
class Page:
    url: str
    domain: str
    status: int | None
    content_type: str | None
    text: str


def _read_body(record: WarcRecord) -> bytes:
    # wget stores bodies exactly as received, so chunked responses still contain the chunk-size lines
    # ("1eb\r\n..."). Common Crawl stores bodies already decoded (it renames the header to
    # X-Crawler-Transfer-Encoding), so this only triggers for our own scrapes.
    if "chunked" in (record.http_headers.get("Transfer-Encoding") or "").lower():
        return b"".join(iterate_http_chunks(record.reader))
    return record.reader.read()


def iter_pages(path: str) -> Iterator[Page]:
    with open(path, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            url = record.headers.get("WARC-Target-URI")
            yield Page(
                url=url,
                domain=tldextract.extract(url).top_domain_under_public_suffix,
                status=record.http_headers.status_code,
                content_type=record.http_headers.get("Content-Type"),
                text=extract_text_from_html_bytes(_read_body(record)),
            )


def iter_wet_pages(path: str) -> Iterator[Page]:
    # WET files hold plain-text "conversion" records (no HTML, no HTTP), so iter_pages can't read them.
    with open(path, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            url = record.headers.get("WARC-Target-URI")
            yield Page(
                url=url,
                domain=tldextract.extract(url).fqdn.lower().removeprefix("www."),  # full hostname, unlike iter_pages
                status=None,
                content_type=record.headers.get("Content-Type"),
                text=record.reader.read().decode("utf-8", errors="replace"),
            )
