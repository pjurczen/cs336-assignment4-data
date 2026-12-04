from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    enc = detect_encoding(html_bytes)
    text = html_bytes.decode(encoding=enc, errors="ignore")
    return extract_plain_text(text)
