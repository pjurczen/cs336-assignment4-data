import argparse
import re

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extraction import extract_text_from_html_bytes

email_regex = r"[a-zA-Z0-9.!#$%&'*+\/=?^_`{|}~-]+@[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*"
email_replacement = "|||EMAIL_ADDRESS|||"

phone_number_regex = re.compile(r"""
    (?<![\w+])                              # don't start mid-word or mid-number
    (?:
        # International: +48 123 456 789 | +44 (0)20 7946 0958 | 0044 20 7946 0958
        (?:\+|00) [1-9]\d{0,2}              # country code
        (?: [ .-]? \(?\d{1,4}\)? ){2,6}     # 2-6 groups of digits
      |
        # North American: 283-182-3829 | (283) 182 3829 | 1-800-555-1234
        (?: 1[ .-]? )?                      # optional leading 1
        (?: \([2-9]\d{2}\) | [2-9]\d{2} )   # area code
        [ .-]? \d{3} [ .-]? \d{4}           # exchange + line number
      |
        # National with leading 0 (UK, DE, FR, ...): 020 7946 0958 | (030) 1234567 | 01.23.45.67.89
        \(?0\d{1,4}\)?                      # area code starting with 0
        (?: [ .-]? \d{2,4} ){2,4}           # 2-4 groups of digits
    )
    (?!\w)                                  # don't end mid-word or mid-number
""", re.VERBOSE)
phone_number_replacement = "|||PHONE_NUMBER|||"

ip_address_regex = r"(\b25[0-5]|\b2[0-4][0-9]|\b[01]?[0-9][0-9]?)(\.(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)){3}"
ip_address_replacement = "|||IP_ADDRESS|||"


def mask_email(text: str) -> tuple[str, int]:
    return re.subn(email_regex, email_replacement, text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    return re.subn(phone_number_regex, phone_number_replacement, text)


def mask_ip_address(text: str) -> tuple[str, int]:
    return re.subn(ip_address_regex, ip_address_replacement, text)


def mask_text(text: str) -> str:
    masked_emails, _ = mask_email(text)
    masked_phone_numbers, _ = mask_phone_numbers(masked_emails)
    masked_ips, _ = mask_ip_address(masked_phone_numbers)
    return masked_ips


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    arg_parser.add_argument("--path", type=str)
    arg_parser.add_argument('--n', type=int, default=1)
    args = arg_parser.parse_args()
    i: int = 0
    lang_predict_count: int = 5

    with open(args.path, 'rb') as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            print(f"Content-Type: {record.http_headers.get('Content-Type', None)}\n")

            print("Content:")
            content = extract_text_from_html_bytes(record.reader.read())
            print(content)
            print()
            masked_text = mask_text(content)
            print("Masked content:")
            print(masked_text)
            print("\n----------------------------------------\n")
            i += 1
            if i == args.n:
                break
