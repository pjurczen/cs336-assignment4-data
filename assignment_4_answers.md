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
| C4 line rules                           |         4,828,399 |     11,094,775 |  not measured |                   30.3% |                  36.0% |
| language identification                 |           191,827 |     10,902,948 |  not measured |                    1.2% |                   1.4% |
| NSFW classifier                         |            99,769 |     10,803,179 |  not measured |                    0.6% |                   0.7% |
| toxicity classifier                     |           244,451 |     10,558,728 |  not measured |                    1.5% |                   1.8% |
| Gopher rules                            |         1,370,446 |      9,188,282 |  not measured |                    8.6% |                  10.2% |
| C4 classifier score (stored, no filter) |                 0 |      9,188,282 |         8.32B |                      0% |                     0% |

On this filtered subset I ran following filtering in this order:

- MinHash + LSH deduplication
- exact line deduplication

Part 2: deduplication in 4 parallel shards (`scripts/select_train_data.py`)

| step                                        | documents removed | documents left | ≈ tokens left | share of documents read | share of all discarded |
|---------------------------------------------|------------------:|---------------:|--------------:|------------------------:|-----------------------:|
| MinHash + LSH (near-duplicate documents)    |           986,384 |      8,201,898 |         7.53B |                    6.2% |                   7.3% |
| exact line dedup (pages left < 5 sentences) |           984,322 |      7,217,576 |         6.26B |                    6.2% |                   7.3% |

This produced 7.22M documents containing ~6.26B tokens, from which I selected documents with highest scores from the C4
quality classifier that were stored from the first pipeline part, to aim for maximum of 4 epochs (with a bit of a safe
margin) during final training run (target training run is 8.6B tokens). As result of that I kept 2.49M documents
(15.7%) that together are around 2.5B tokens. This should result in doing around 3.5 epochs on the dataset during
the training run.

Part 3: selection by C4-classifier score (`scripts/select_train_data.py`)

| step                                  | documents removed | documents left | ≈ tokens left | share of documents read | share of all discarded |
|---------------------------------------|------------------:|---------------:|--------------:|------------------------:|-----------------------:|
| keep highest scores up to 2.5B tokens |         4,725,086 |      2,492,490 |         2.50B |                   29.7% |                  35.2% |
| **kept in total**                     |                   |  **2,492,490** |     **2.50B** |               **15.7%** |                        |

≈ tokens = characters / 4.7, the ratio measured with the GPT-2 tokenizer on a sample of the filtered data (61.97M
characters gave 13.16M tokens). The filtering script only counted documents, so token counts before and within part 1
were not measured. The selection kept the documents with a C4-classifier score >= 0.047.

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

## 4 Problem (inspect_filtered_data): Inspect filtered data

**(a)**

1st Example:
https://industrialsewingmachinereviews.biz/8700_head_portable_sewing_machine_industrial_leather_sewing_tool_65807.htm
p_c4=0.104  (3,713 chars)
Specification Material: Iron Machine Head: 8700 Color: White Mounting Type: Freestanding Process: High-temperature Spray
Painting Sewing Line: 1 Kind (Straight Line) Maximum Sewing Length: 0.5cm/0.197in Package Size: 255565cm/9.842125.59inch
Product Size: 481825cm/18.897.089.84inch Gross Weight: 28kg/61 lbs Package Includes 1 Straight Stitch Sewing Machine 1
English Operation Manual Other Accessories for Assembly. 8700 Head - Portable Sewing Machine Industrial Leather Sewing
Tool. Sewing Line: 1 Kind (Straight Line). Maximum Sewing Length: 0.5cm/0.197in. Package Size: 255565cm/9.842125.59inch.
Product Size: 481825cm/18.897.089.84inch. 1 Straight Stitch Sewing Machine. Please note that if parts are missing, it
may cause personal injury, and we recommend wearing safety devices (not included) for operation.
It can be used with a clutch motor, a table and an energy-saving belt motor (not included). Please read the operating
manual completely before use. And pay particular attention to the safety instructions included.
Please allow the slight color difference caused by the shooting light and 1-3 cm error due to manual measurement, and
make sure you do not mind before ordering. Last and Durable: This product is made of high-quality iron and adapts a
high-temperature spray paint treatment, which is strong, durable, wear-resistant, not easy to deform, and has a long
service life.
Excellent Sewing: The sewing needle can be moved up and down by turning the handwheel, and The clearly ma

Conclusion: this example is a sort of guide. It's not very bad but it is a bit technical and doesn't have fluency as
the validation set does. Probably the numbers pull the quality score down.

2nd Example:
https://teentrust.ng/milky-doughnut-a-sweet-sensation/
p_c4=0.214  (2,071 chars)
Milky doughnuts have recently captured the hearts and taste buds of Nigerians, quickly becoming a viral sensation. From
flooding social media feeds to earning reviews from bloggers and even being mentioned in national health discussions,
this sweet delight is now the talk of the town.
Doughnuts have always been a common snack, especially for school children in Nigeria. They are affordable, easy to
prepare, and readily available, often considered inferior to more luxurious treats like cakes and pies. Yet, the arrival
of milky doughnuts has turned this perception on its head, with Nigerians enthusiastically joining the “Milky Doughnut
Gang.”
At first glance, the appeal of milky doughnuts lies in their creamy outer layer, enticing both the eyes and the taste
buds.
If you would like to try making these delectable delights yourself, here’s a step-by-step guide to recreating the magic
of milky doughnuts at home.
Milk Filling: Evaporated, powdered, and condensed milk. Powdered milk is also used for coating.
Whisk yeast, warm water (or liquid milk) and sugar. Let it proof for 510 minutes until foamy. Add flour, powdered milk
(optional), eggs, salt, vanilla, and the yeast mixture into a mixing bowl.
Mix on low speed (or manually) for 2 minutes until a dough forms.
Add softened butter and mix for 57 minutes until the dough becomes slightly sticky.
Lightly grease a bowl, place the dough inside, and rub oil on it to prevent drying.
Cover and let it rise for 1 hour and 30 minutes.
Cut par

Conclusion: this seems like a cooking guide and should be fine for language modelling.

3rd Example:
https://weeklysauce.com/childbirth-now-costs-nearly-3000-for-insured-americans/
p_c4=0.615  (4,592 chars)
Better have some savings stored up before you rush to the delivery room: A new analysis shows the average out-of-pocket
expense for delivering a child in the United States is nearly $3,000, even if you’re insured.
Other studies have looked at the costs for specific services, such as Cesarean sections versus vaginal deliveries, but
those are only a small part of the picture. The road to recovery after giving birth can take a network of care,
including a host of doctors and even therapists. So, the Kaiser Family Foundation analysis took a comprehensive view of
the cost of pregnancy, including elements of post-delivery care.
“As someone who’s been pregnant before, I know that’s not the only cost that comes up,” said Cynthia Cox, co-author of
the analysis and a vice president at the Kaiser Family Foundation (KFF). “There’s postnatal care, postpartum care, but
other things that may come about as well, like physical therapy.”
The analysis comes on the heels of the U.S. Supreme Court ruling that overturned the 1973 landmark Roe v. Wade decision
guaranteeing women the right to an abortion. The new ruling could mean women who are denied abortions in states where
the procedure is no longer legal could face hefty health care costs if they decide to have a child, even if they can’t
afford it.
To determine just how much childbirth costs, the KFF researchers examined private insurance data from the IBM MarketScan
Encounters Database from 2018 through 2020, and compared the average health s

Conclusion: this is a fluent article, seems fine for language modelling.

4th Example:
https://www.southerninlaw.com/2017/08/recent-things-birthday-preparations-and-hulking-out.html
p_c4=0.411  (4,049 chars)
Helloooo lovelies! This is the last time I'll be writing to you as a 24 year old because tomorrow is my birthday and I
am then a quarter of a century old.
Holyyyyy cow. Meanwhile I still get asked for ID, still get asked how my day was at school (almost every time I go to
the grocery store) and am constantly asked what I'm going to study at university now that I've finished the HSC.... um
yeah... if that was the case, I've had a 7 year long "gap year".
But luckily, I'm going to catch you up on what's really been happening in my world recently.
Recent Surprises: The beautiful Megan sent me a surprise birthday gift that I totally wasn't expecting! The package
arrived yesterday and I saw the Book Depository label and thought "huh?! I thought the book I preordered wasn't due out
until October!" and then I opened it and thought "huh? I didn't order this" - but then I thought again and knew exactly
who it was that had ordered it! My sweet New Zealand friend!
THANK YOUUUUUU again, my sweet friend!
Recent Weight Lifting: The other day I was walking in the park when my Mum sent me the first photo. She was just about
to leave for work when she realised one of the potted trees had fallen into the pool with the wind the night before.
She's got carpal tunnel issues at the moment so I knew she couldn't go out - and I knew that Jesse was interstate for
work for the day so he couldn't get it out - so I decided to hulk out and haul that thing out of the pool myself.
I don't actually know how

Conclusion: This looks like a blogpost, it contains some slang, which might have caused lower score, but general
fluency for language modelling seems okay-ish.

5th Example:
https://stopsmokingcigarettenow.com/category/how-to-quit-smoking-cigarettes/
p_c4=0.985  (1,784 chars)
The dangers of second hand smoke are well documented. Now, those that make the second-hand toxins are at risk of getting
a double dose of unhealthy air, courtesy of themselves.
A recently study shows that smokers who inhale their own secondhand smoke in enclosed spaces add significantly to the
health risks associated with cigarette smoking.
The study, published in Environmental Health, shows that for a smoker who smokes 14 cigarettes a day, inhaling his or
her own secondhand smoke by smoking in an enclosed space results in exposure to the equivalent of smoking another 2.6
cigarettes.
According to reports, researchers say the results contradict the prevailing assumption that the additional dangers of
inhaling secondhand smoke would be negligible in comparison to the risks associated with directly inhaling cigarette
smoke for smokers.
Researchers analyzed the contribution of secondhand smoke to total carcinogen (the cancer causing-compounds in tobacco)
exposure in 15 smokers who worked as newsagents in Italy.
The results showed that secondhand smoke accounted for between 15 and 23 percent for regular cigarettes and 21 and 34
percent for light cigarettes of a measure of carcinogen exposure.
The average smoker in the study smoked 14 cigarettes per day; inhaling of the smoker’s own secondhand smoke added the
carcinogen equivalent of smoking another 2.6 regular cigarettes, according to the study.
In addition, inhaling secondhand smoke from other smokers in the environment added the

Conclusion: this looks like our best example. It's fluent and is written in a coherent langauge.

**(b)**

=== [c4_clean] https://navamenecesflooringllc.com/404
404
(214) 515-8613
Home
About
Services
Hardwood Floor Refinishing
Dallas, TX
Plano, TX
Allen, TX
Carrollton, TX
Hardwood Floor
Installation
Dallas, TX
Plano, TX
Allen, TX
Carrollton, TX
Vinyl Plank Flooring
Installation
Dallas, TX
Plano, TX
Allen, TX
Carrollton, TX
More Services
Hardwood Floor Installation
Hardwood Floor Refinishing
Laminate Floor Installation
Engineered Wood Floor Installation
Floor Repair & Maintenance
Luxury Vinyl Plank (LVP) Installation
Vinyl Flooring in Dallas, TX
Hardwood Flooring Dallas, TX
More Locations
Gallery
Blog
Contact
Reviews
404
The page can not be found
It is possible that the page you are looking for has been deleted,
has changed its name or is temporarily unavailable.
Back to Home
@ 2025 - Nava Meneces Flooring LLC | All Rights Reserved

Conclusion: removal was justified, it is a list of some strings, it isn't fluent at all and wouldn't teach much a model.

=== [lang] https://hspop.uw.edu/publication/an-ounce-of-prevention-what-are-the-returns-second-edition-1999/
An ounce of prevention ... what are the returns? Second edition, 1999. - Health Systems and Population Health
University of Washington
Health Systems and Population Health
SCHOOL OF PUBLIC HEALTH
About
Meet the Leadership
Meet the Faculty
HSPop Facts
Join the Team
Equity, Diversity, and Inclusion
Equity, Diversity, and Inclusion Resources
Equity, Diversity, and Inclusion News
HSPOP Talks
Make a Gift
Contact Us
Academic Experience
Academic Programs
Health Services Doctor of Philosophy
Health Systems and Population Health Master of Science
Health Systems and Population Health Master of Public Health
Online Master of Public Health
Community-Oriented Public Health Practice Master of Public Health
Master of Health Administration
Executive Master of Health Administration
Master of Health Informa

Conclusion: the language is still very not-fluent, didn't pass our english language filter probably
because of many unique names.

=== [nsfw] https://fapflex.com/videos/ellie_tay__ethan_seeks_ellie_tay_fixes_a_sandwich_for_sons_friend_before_having_him_feed_her_his_sausage__32705
FapFlex's finest: Ellie Tay in Ellie Tay fixes a sandwich for son's friend before having him feed her his sausage
Home
Videos
Tags
Stars
Contacts
Enter
0%
Rating of the video
0 0
Views: 469
Duration: 00:25:38
Tags: All Sex Mature Big Fake Tits Straight Oral Sex Naughty America Sexy SiteRip MILFs Mommy My Friend
Stars: Ellie Tay Ethan Seeks
Ellie Tay in Ellie Tay fixes a sandwich for son's friend before having him feed her his sausage
Ethan stops by to meet up with his friend, but his friend is out. That's OK as his friend's mom, Ellie Tay, invites
Ethan in and makes him a sandwich. Ethan takes this opportunity to get some clout by going live and broadcasting rumors
of Ellie making him a sandwich after having sex with him. Ellie catches Ethan in the act though. He explains that it's
only a

Conclusion: obviously correctly filtered out as NSFW.

=== [toxic] http://www.babellibrary.com/2015/09/the-theater-of-babel-1122-i-condescend.html
Babel Library: The Theater of Babel #1122: I condescend ?
skip to main | skip to sidebar
Babel Library
The Library is unlimited but periodic.If an eternal traveler should journey in any direction, he would find after untold
centuries that the same volumes are repeated in the same disorder-which, repeated, becomes order: the Order. My solitude
is cheered by that elegant hope. Jorge Luis Borges
Thursday, September 10, 2015
The Theater of Babel #1122: I condescend ?
Yeraz : a trigrammic appertinence always equalised
Nellie : the type of remiss women the reader shall complain
Karianna : the type of cerial callgirl the public shall critic
Nejm : a crafty one-eighth sometime ligated
Sébus : an easy-going gramineous looch
Axele : the type of datable zulu we will disgusts
1st Act
Nejm, disseminati

Conclusion: this looks like a scene from an act that got wrongly classified as toxic, however it probably wouldn't
add much value to our C4 dataset because of a format it is written and probably would have been dropped by quality
classifier later.

=== [gopher] https://dtjsoft.com/2015/10/22/what-the-good-shepherd-doesnt-do/
What The Good Shepherd Doesn't Do
↓
JAVASCRIPT IS DISABLED. Please enable JavaScript on your browser to best view this site.
Andrew Bernhardt's Home Page
Search for:
Home
Writings
Apologetics
My Books
Recommended Reading
Ghana-Trip-(2005)
Mazes
DTJ-BBS
Contact Me
Home→Jesus Christ→What The Good Shepherd Doesn’t Do
Post navigation
← Zombie Ants and the Flesh
“Say These Words…” →
What The Good Shepherd Doesn’t Do
Andrew Bernhardt's Home Page Posted on October 22, 2015 by Andrew Bernhardt October 22, 2015
The Good Shepherd (Jesus) doesn’t…
… Leave me hungry,
… “Feed” himself at my expense,
… Leave me unprotected from predators and robbers,
… Leave me where I was driven to,
… Abandon me when I stray away,
… Let me stay “weak” or “sick”,
… Consider me just a business burden (as the hired shephe

Conclusion: this got correctly filtered out by the Gopher filter.

## 4 Problem (filter_data): Filter data for language modeling

**(c)**

No adjustments, I think the results of our trained C4 quality classifier were decent.

## 4 Problem (tokenize_data): Tokenize data

My dataset contains 2,601,787,518 tokens.

