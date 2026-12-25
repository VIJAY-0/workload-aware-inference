# How many people can one GPU serve?

Results of the first full test, 25 December 2026.

## In short

- **We estimate that the best setup serves about twice as many people as the default, and its answers look just as good.** It uses a compressed model and page pictures at 3/4 size.
- The test measured a 3x gain. Part of that came from repeated questions, so **about 2.3x is our rough estimate** for fresh ones. The next test must confirm it.
- Half-size pictures are much faster, but the answers get worse. We don't use them.
- This gain comes from settings only. Nothing in the engine itself has been changed yet.

## What we tested

| | |
|---|---|
| Task | Answer a question by looking at 3 page pictures full of charts and tables |
| Documents | 2,313 pages: FDA slide decks and 2 medical books |
| Questions | 364, from [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals) |
| Model | Qwen3-VL-8B-Instruct |
| Engines | vLLM 0.35.0 and SGLang 1.0.1 |
| Machine | AWS g6e.2xlarge with one NVIDIA L40S (48 GB), $2.24 an hour |

Each simulated user asks a question, waits for the full answer, then asks the next one. A setup passes at a given number of users if 95% of questions meet both limits:

- the first word comes within 2 seconds
- after that, each word piece (token) takes at most 50 ms

## Speed

| Setup | Most users at once | Answers a minute | Cost per 1,000 answers |
|---|---|---|---|
| Default vLLM | 8 | 117 | $0.32 |
| Compressed model (FP8) | 8 | 146 | $0.26 |
| **Compressed + 3/4-size pictures (768 px)** | **24** | **334** | **$0.11** |
| Compressed + half-size pictures (512 px) | 64 | 925 | $0.04 |
| 3/4 size + pages always in the same order | 24 | 336 | $0.11 |
| Same + reads up to 8,192 tokens a step | 24 | 335 | $0.11 |
| Same + reads up to 16,384 tokens a step | 24 | 340 | $0.11 |
| 3/4 size + same order, on SGLang | 16 | 254 | $0.15 |
| Default again, as a check | 8 | 119 | $0.31 |

No question failed. The default gave nearly the same result at the start and at the end, so the comparison is steady.

- **What helped:** the compressed model, and above all smaller pictures.
- **What didn't:** a fixed page order and bigger reading steps changed almost nothing. SGLang, with its default settings, was slower than vLLM.

## How much of the gain is real

Users picked at random from only 364 questions, so many questions came up more than once. A repeated question is cheap, because the engine still remembers it. Faster setups get through more questions, so they saw more repeats.

| Setup, at its most users | First-time questions | Measured gain | Estimate for fresh questions |
|---|---|---|---|
| Default | 79% | 1x | 1x |
| 3/4 size | 59% | 2.9x | about 2.3x |
| Half size | 26% | 7.9x | about 3.4x |

Gains here are in answers per minute. The estimates are calculated from how fast each setup reads new input. They are not measured.

## Answer quality

| Setup | Key numbers that match the reference answer | Words that match |
|---|---|---|
| Default | 60.8% | 52.5% |
| Default again | 61.3% | 52.4% |
| Compressed | 63.1% | 52.2% |
| **3/4 size** | **61.4%** | **52.4%** |
| Half size | 54.9% | 49.2% |
| SGLang, 3/4 size | 62.7% | 52.6% |

- This is an automatic comparison on 361 questions; 161 of them have numbers to match. Three questions were left out because their [reference answers are wrong](../../../quality/answer_check.md).
- Differences of 1 or 2 points mean little.
- We also read 50 questions side by side for the default, 3/4 size and half size, against the reference answers. 3/4 size was as good as the default. Half size sometimes gave no answer or misread a chart.
- These scores compare setups. They are not the share of correct answers, which hasn't been measured yet.

## Finding the right pages

A page counts as found if at least one correct page is in the top 3, over all 364 questions.

| Search method | Found |
|---|---|
| By page text | 80% |
| By page text, then re-ranked | 82% |
| **By page picture** | **88%** |

On the 100 questions used for choosing settings, adding text search to picture search gained almost nothing. Picture search alone is the simplest good choice.

The speed test used pages from the earlier text search, so better search can still improve the answers.

## What holds the GPU back

- **Memory isn't the limit.** With the default setup and 24 users, only about 31% of the working memory (KV cache) was in use, and almost no questions were queuing.
- **New questions interrupt everyone.** With 1 user, the longest pause while writing is typically 0.02 seconds. With 8 users it is 0.23 seconds, because the GPU stops writing to take in a new question's pages.
- **The engine remembers few pictures.** vLLM's default picture memory holds 16,384 tokens, roughly 20 full-size pages out of 2,313.

We think looking at the same pages again and again is a large part of the work. This test didn't separate that time from the time spent reading, so it still has to be measured.

## Limits of this test

- Each result is one 60-second run.
- The numbers of users were tested in steps (1, 8, 16, 24, 32, 48, 64, 96, 128), so the true maximum lies between two steps.
- Half size at 64 users passed only just, at 49.9 ms.
- Real users ask follow-up questions and return to popular pages. This test had neither.

## Proposed next step

1. Test with fresh questions, and with popular pages coming up as often as in real RAG traffic.
2. Measure how much time goes into looking at pictures.
3. Give the engine's picture memory much more room, so each page is looked at once and then reused. If step 2 shows that this time is small, stop there.

## Files

[summary.csv](summary.csv) has every measurement for every setup and number of users. [setups.py](../../setups.py) has the exact settings, and the [serving guide](../../README.md) explains how to run the test again. The test ran on commit `5c023f4`. Raw logs are not in git.
