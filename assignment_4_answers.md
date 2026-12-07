# CS336 Assignment 4 — Written Answers

## 2.1 Problem (look_at_cc): Looking at Common Crawl

**(a)**

First web page in Common Crawl is http://020bld.cn.vauofnj.cn/html/991f998999.html

I can tell its about removing stains from a flower, its a guide how to do that,
although it is in chinese so I had to use translator. The page is not longer accessible.

**(b)**

There seems to be navigation and contact form parts extracted as content of the page, as well as contact information
like email, telephone number etc. that should have been filtered out. Some parts are low quality and might negatively
impact model performance like learning "Address: Contact Address Contact Address Contact Address". This page does
contain useful information though, it's an entry from industry encyclopedia and model would learn how to wash out
stains from lily pollen.

**(c)**

It could be valuable training example when building a dataset for chemistry or biology domain, e.g. apps about plants
or for an app that would identify best cleaning method for a particular type of stain.
It might not be great data for coding domain.

**(d)**

1. language: chinese
   domain: 021sakura.com
   page type: some sort of news landing page

2. language: chinese
   domain: 044mm.com
   page type: porn

3. language: chinese
   domain: 0553njl.com
   page type: some sort of landing page

4. language: chinese
   domain: 0553njl.com
   page type: blog-report entry

5. language: chinese
   domain: 07921.cn
   page type: some sort of job board

6. language: chinese
   domain: 07921.cn
   page type: some sort of job board

7. language: english
   domain: 100.ubc.ca
   page type: landing page

8. language: russian
   domain: 11235813.org
   page type: login page

9. language: russian
   domain: 123-market.ru
   page type: category selection in ecommerce

10. language: german
    domain: 128437.homepagemodules.de
    page type: personal profile page on a forum

11. language: chinese
    domain: 168ps.com
    page type: movie review page

12. language: chinese
    domain: 198gg.com
    page type: porn

13. language: greek
    domain: 1pekesat-exae.mysch.gr
    page type: forum landing page

14. language: english
    domain: 2019.whitehorseartshow.com.au
    page type: art advertisement page

15. language: chinese
    domain: 223hei.com
    page type: porn

16. language: chinese
    domain: 250a.com
    page type: purchasable dating courses

17. language: chinese
    domain: 26888hd3.com
    page type: online casino

18. language: english
    domain: 2e-vaucresson-garches.agse.fr
    page type: blog

19. language: japanese
    domain: 377410.com
    page type: landing page

20. language: chinese
    domain: 37online.com
    page type: news article

21. language: chinese
    domain: 3iio8u.xyyanglao.com
    page type: company blog

22. language: chinese
    domain: 4008881886.cn
    page type: company landing page

23. language: chinese
    domain: 431dd.com
    page type: porn

24. language: chinese
    domain: 432149.com
    page type: book or a story

25. language: chinese
    domain: 4406163.com
    page type: landing page

Only one was high quality, example 24.

## 2.2 Problem (extract_text): HTML to text conversion

**(b)**

Quality of the extraction seems better, formatting of the source seems to be better represented, some noise is omitted.
The true page content is visible in both.

## 2.3 Problem (language_identification): Language identification

**(b)**

We could face issues that the model learned mixing languages if the sources contained more languages. The model could
start responding partially in one and partially in other language. To counter those issues we could specify a high
threshold (e.g. 99.9%) of confidence and exclude sources with mixed languages. We could also use multiple models to
identify language and only include sources that contain consistent classification.

**(c)**

There are no obvious classifier errors, however classification is not perfect, it detects other languages in english
text and lowers confidence in english. It looks hard to predict confidently that text is english. This might be caused
by missing text fluency and other characters used in the content like numbers and also similarities between languages.
It's seemingly easy to identify languages like chinese or japanese mainly because of their unique unicode characters.
We probably should try to determine english confidence relatively high and also check if there are no other languages
predicted by the model at the same time in same text, as some sources do mix-in other languages. Probably other better
criteria would be to try to determine content's fluency and coherence other than just identifying language.

## 2.4 Problem (mask_pii): Personally identifiable information

**(d)**

The model might learn to answer with that pattern when asked about phone number, email or IP. Solution to this might be
treating those as special tokens that the model never learns to generate. We could exclude them when calculating our
cross entropy loss. Another solution would be to replace those real PII with placeholder values like
example@example.com. There is another issue in the approach we took, we might mask public information that it would be
beneficial to contain in the training data. To address this we could do white-listing or train a model that recognizes
public data.

**(e)**

False positives: 2026-|||PHONE_NUMBER|||:13 (a date identified as a phone number),
admin@aa.com (public email masked as PII), "PageGen in 0.|||PHONE_NUMBER||| seconds."

False negatives:
full names, usernames, physical addresses "150, rue Child, local 008 Coaticook", some phone numbers "+7 (925) 319-17-56"

## 2.5 Problem (harmful_content): Harmful content

**(c)**

Problems we might have is:

- the model might not learn what toxic or harmful means and it wouldn't have enough understanding of those concepts to
  enable SFT in post-training to teach the model how to react to such prompts
- it might make the model biased since classifiers could be biased and might not understand the social context and
  the classifiers might categorize certain groups like LGBTQ+ or races as associated with toxic speech if they occur
  more often in crawled data that way causing this content to be filtered out

Better approaches could be:

- downsampling harmful/toxic content
- flagging content with special tokens ||good|| / ||bad||
- fine-tuning thresholds of filtering

**(d)**

It didn't detect chinese porn sites at all. It however falsely detected some weird sequence of bytes as not safe for
work with 50% confidence, even though it's simply low quality document. In 100 examples there were 4 not safe for work
and 2 toxic detected. When an example was harmful the reported confidence was almost 100%, so setting it at 95% would
be good choice.

## 2.6 Problem (gopher_quality_filters): Gopher quality filters

**(b)**

The filter works for most of the cases as I would expect it to. The problem is however, that we are filtering languages
without spaces between words like Chinese, Japanese, Thai etc. because of how our rules measure words length and words
count.

## 4 Problem (filter_data): Filter data for language modeling

**(a)**

I filtered a sampled subset of CommonCrawl data using C4 filters to generate a set of negative examples and used data
from validation set as positive examples to train a fasttext quality classifier. Then I ran following filters on full
2500 CC
WET files to obtain a pre-processed filtered subset in this order:

- same C4 filter rules
- language filter (english sources only
- Not-Safe For Training classifier
- Toxicity classifier
- Gopher quality classifier
- C4 quality classifier mentioned above trained on validation set and sampled CommonCrawl data

Part 1: per-document filters on all 2,500 WET files (`scripts/filter_wet_files.py`)

| step                                    | documents removed | documents left | ≈ tokens left | share of documents read | share of all discarded |
|-----------------------------------------|------------------:|---------------:|--------------:|------------------------:|-----------------------:|
| documents read                          |                   |     15,923,174 |  not measured |                         |                        |
| C4 line rules                           |         4,828,399 |     11,094,775 |  not measured |                   30.3% |                  34.9% |
| language identification                 |           191,827 |     10,902,948 |  not measured |                    1.2% |                   1.4% |
| NSFW classifier                         |            99,769 |     10,803,179 |  not measured |                    0.6% |                   0.7% |
| toxicity classifier                     |           244,451 |     10,558,728 |  not measured |                    1.5% |                   1.8% |
| Gopher rules                            |         1,370,446 |      9,188,282 |  not measured |                    8.6% |                   9.9% |
| C4 classifier score (stored, no filter) |                 0 |      9,188,282 |         9.77B |                      0% |                     0% |

On this filtered subset I ran following filtering in this order:

- MinHash + LSH deduplication
- exact line deduplication

Part 2: deduplication in 4 parallel shards (`scripts/select_train_data.py`)

| step                                        | documents removed | documents left | ≈ tokens left | share of documents read | share of all discarded |
|---------------------------------------------|------------------:|---------------:|--------------:|------------------------:|-----------------------:|
| MinHash + LSH (near-duplicate documents)    |           986,384 |      8,201,898 |         8.85B |                    6.2% |                   7.1% |
| exact line dedup (pages left < 5 sentences) |           984,322 |      7,217,576 |         7.35B |                    6.2% |                   7.1% |

This produced 7.22M documents containing ~7.35B tokens, from which I selected documents with highest scores from the C4
quality classifier that were stored from the first pipeline part, to aim for maximum of 4 epochs (with a bit of a safe
margin) during final training run (target training run is 8.6B tokens). As result of that I kept 2.09M documents
(13.1%) that together are around 2.5B tokens. This should result in doing around 3.5 epochs on the dataset during
the training run.

Part 3: selection by C4-classifier score (`scripts/select_train_data.py`)

| step                                  | documents removed | documents left | ≈ tokens left | share of documents read | share of all discarded |
|---------------------------------------|------------------:|---------------:|--------------:|------------------------:|-----------------------:|
| keep highest scores up to 2.5B tokens |         5,128,065 |      2,089,511 |         2.50B |                   32.2% |                  37.1% |
| **kept in total**                     |                   |  **2,089,511** |     **2.50B** |               **13.1%** |                        |

≈ tokens = characters / 4 (a rough average for English with the GPT-2 tokenizer). The filtering script only counted
documents, so token counts before and within part 1 were not measured.

**(b)**

Runtime on the 2,500 WET files (wall-clock, on Modal):

| step                                                               | runtime         | parallelism                                   |
|--------------------------------------------------------------------|-----------------|-----------------------------------------------|
| per-document filters + C4 classifier score (`filter_wet_files.py`) | 28 min          | 625 files on up to 128 single-core containers |
| MinHash + exact line deduplication (`select_train_data.py`)        | ~2 h 25 min     | 4 shards in parallel, 1 core each             |
| selection by C4 classifier score (`select_train_data.py`)          | 46 s            | 1 container                                   |
| **total**                                                          | **~2 h 55 min** |                                               |

Projection to the entire dump (`CC-MAIN-2026-17` has 100,000 WET files, 40× as many):

| step                 | work            | estimated runtime                                                                                                                                                           |
|----------------------|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| per-document filters | 40×             | ~19 h with the same 128 containers; ~30 min with 40× as many (parallel per file)                                                                                            |
| deduplication        | ~370M documents | ~2.5 h with 160 shards of the current size, but duplicates only found within each shard; global dedup needs a distributed implementation (the signatures alone are ~300 GB) |
| selection            | 40× the scores  | a few minutes (reads only scores and lengths)                                                                                                                               |
