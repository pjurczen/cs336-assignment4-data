"""Build data/c4.train and data/c4.valid: Paloma C4-100-domains validation docs (c4) vs. English Common Crawl (cc).

Example:
    uv run python scripts/build_c4_dataset.py
"""

import random

import numpy as np
import tldextract
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tqdm import tqdm
from transformers import AutoTokenizer

from cs336_data.classifier import clasify_toxic_speech, classify_nsfw
from cs336_data.common import get_shared_assets_path
from cs336_data.duplication import remove_repeated_lines
from cs336_data.language import identify_language
from cs336_data.quality import c4_clean, gopher_quality_filter
from cs336_data.warc import Page
from cs336_data.wet_files import EnglishWetFiles

EOT = 50256

C4_TOP_DOMAINS = [
    "www.nytimes.com", "en.wikipedia.org", "www.latimes.com", "www.theguardian.com",
    "www.huffpost.com", "patents.google.com", "www.businessinsider.com", "www.forbes.com",
    "www.eventbrite.com", "link.springer.com", "www.chicagotribune.com", "www.foxnews.com",
    "www.aljazeera.com", "www.dailymail.co.uk", "www.ncbi.nlm.nih.gov", "www.express.co.uk",
    "en.m.wikipedia.org", "www.cnet.com", "www.telegraph.co.uk", "www.theatlantic.com",
    "forums.macrumors.com", "www.oreilly.com", "www.washingtonpost.com", "www.zdnet.com",
    "www.foxbusiness.com", "www.reuters.com", "www.ibtimes.co.uk", "www.rt.com",
    "www.prweb.com", "www.deviantart.com", "www.si.com", "www.bbc.com",
    "github.com", "nypost.com", "itunes.apple.com", "www.instructables.com",
    "www.youtube.com", "www.booking.com", "www.etsy.com", "www.marketwired.com",
    "sites.google.com", "www.baltimoresun.com", "www.agreatertown.com", "www.npr.org",
    "www.fool.com", "www.tripadvisor.com", "www.bbc.co.uk", "lists.w3.org",
    "mashable.com", "disneyparksmomspanel.disney.go.com", "www.cnbc.com", "answers.sap.com",
    "homestars.com", "www.hindustantimes.com", "www.reference.com", "www.city-data.com",
    "medium.com", "app-wiringdiagram.herokuapp.com", "www.csmonitor.com", "www.adweek.com",
    "docs.microsoft.com", "www.yahoo.com", "www.thesun.co.uk", "www.nydailynews.com",
    "www.dailystar.co.uk", "fineartamerica.com", "www.kickstarter.com", "uk.reuters.com",
    "www.insiderpages.com", "www.inquisitr.com", "lists.debian.org", "www.straitstimes.com",
    "www.cbsnews.com", "simple.wikipedia.org", "deadline.com", "www.androidheadlines.com",
    "www.wired.com", "www.bustle.com", "premium.wpmudev.org", "www.librarything.com",
    "mail-archives.apache.org", "scholars.duke.edu", "www.glassdoor.com", "www.pcworld.com",
    "www.shutterstock.com", "myemail.constantcontact.com", "www.eventbrite.co.uk", "www.fastcompany.com",
    "www.firstpost.com", "www.entrepreneur.com", "www.breitbart.com", "techcrunch.com",
    "www.nme.com", "www.ndtv.com", "finance.yahoo.com", "archives.lib.state.ma.us",
    "www.gsmarena.com", "www.lonelyplanet.com", "www.ign.com",
]
C4_DOMAINS = {d.removeprefix("www.") for d in C4_TOP_DOMAINS}


def load_positive_docs() -> list[str]:
    data = np.fromfile(f"{get_shared_assets_path()}/tokenized_paloma_c4_100_domains_validation.bin", dtype=np.uint16)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    ends = np.flatnonzero(data == EOT)  # positions of every separator
    pieces = np.split(data, ends + 1)  # cut right after each one
    docs_ids = [p[p != EOT] for p in pieces]  # remove the separator from each piece
    docs_ids = [p for p in docs_ids if len(p) > 0]  # drop empty pieces
    return [tokenizer.decode(d, clean_up_tokenization_spaces=False) for d in docs_ids]


def iter_wet_pages(path):
    # WET files hold plain-text "conversion" records (no HTML, no HTTP), so iter_pages can't read them.
    with open(path, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            url = record.headers.get("WARC-Target-URI")
            yield Page(
                url=url,
                domain=tldextract.extract(url).fqdn.lower().removeprefix("www."),  # full hostname, to match the C4 list
                status=None,
                content_type=record.headers.get("Content-Type"),
                text=record.reader.read().decode("utf-8", errors="replace"),
            )


def passes_basic_filters(page: Page) -> bool:
    label, conf = identify_language(page.text)
    if label != "en" or conf < 0.80:
        return False

    label, conf = classify_nsfw(page.text)
    if label == "nsfw" or conf < 0.99:
        return False

    label, conf = clasify_toxic_speech(page.text)
    if label == "toxic" or conf < 0.99:
        return False

    return gopher_quality_filter(page.text)


def passes_domain_filter(page: Page) -> bool:
    return page.domain not in C4_DOMAINS


def build_negative_texts(source, n: int) -> list[str]:
    texts = []
    for page in tqdm(iter_wet_pages(source), desc="cc"):
        if not passes_domain_filter(page):
            continue
        page.text = c4_clean(page.text) or ""  # the C4 positives went through the same cleaning
        if page.text and passes_basic_filters(page):
            texts.append(page.text)
            if len(texts) == n:
                break
    return texts


def main() -> None:
    positive_examples = [f"__label__c4 {' '.join(doc.split())}" for doc in load_positive_docs()]

    n_needed = len(positive_examples)
    negative_texts = []
    for source in EnglishWetFiles().load_or_create():
        negative_texts.extend(build_negative_texts(source, n_needed - len(negative_texts)))
        if len(negative_texts) >= n_needed:
            break
    # C4 removed boilerplate repeated across pages with its corpus-wide dedup, so drop repeated lines here too.
    # The "\n" makes a page's last line count the same as that line elsewhere.
    deduped = remove_repeated_lines([text + "\n" for text in negative_texts])
    deduped = [c4_clean(text) for text in deduped]  # drop pages left with < 5 sentences
    negative_examples = [f"__label__cc {' '.join(text.split())}" for text in deduped if text]
    print(f"{len(negative_texts)} negatives collected, {len(negative_examples)} left after removing repeated lines")

    rng = random.Random(0)
    n = min(len(positive_examples), len(negative_examples))
    examples = rng.sample(positive_examples, n) + rng.sample(negative_examples, n)
    rng.shuffle(examples)

    n_valid = len(examples) // 10
    valid, train = examples[:n_valid], examples[n_valid:]

    for path, lines in [("data/c4.train", train), ("data/c4.valid", valid)]:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} examples to {path}")


if __name__ == "__main__":
    main()
