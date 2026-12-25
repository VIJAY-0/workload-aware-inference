# What's done and what happens next, in RAG terms

## Context

We're building a multimodal RAG: it answers questions from documents where the answer is often inside a chart or table. The main goal is to serve as many people as possible on each GPU, without worse answers.

**In one line:** the whole RAG works on your PC with small models. Next we tune the generation step on the GPU, then upgrade retrieval, then scale to several GPUs.

## 1. The RAG pipeline: what's done

**Indexing (once per document)**

| RAG step | How ours works | Status |
|---|---|---|
| Ingestion | 50 FDA slide decks and 2 medical books, 2,313 pages | Done |
| Parsing | Page text by OCR; 715 charts, pictures and tables cut out | Done |
| Chunking | **One page = one chunk**, so a chart stays with its title and notes | Done |
| Text embedding | mxbai-edge-colbert: 548,114 vectors, about 237 per page | Done |
| Image embedding | Page pictures turned into vectors, to find charts by how they look | Done |
| Vector store | One SQLite file, `data/rag.db`, 992 MB, with pages, figures and vectors | Done |

**Answering (every question)**

| RAG step | How ours works | Status |
|---|---|---|
| Retrieval | Finds the best 20 pages by text | Works; image search still missing |
| Re-ranking | A small model picks the best 3 of those 20 | Works, but **doesn't improve results** |
| Augmentation | The prompt gets the 3 **page pictures** and a list of their figures | Done |
| Generation | Qwen3-VL looks at the pages and writes the answer | Works with the 2B model; 8B on the GPU next |
| Output | Text, the chart or table, and sources, on a webpage | Done |

**Example that works today:** "What was the first cycle CR rate for the FY2015 cohort?" gives "71%", with the right table shown.

## 2. Where it stands in numbers

| What | Now | Target |
|---|---|---|
| Retrieval: a correct page is in the top 3 | 78% | 95% |
| Generation: answers that are correct | Not measured yet | 65%, about the best published system on this data |
| Time per answer | about 90 s on this PC, nearly all generation | First word within 2 s on the GPU |
| Users at once per GPU | 8 with default vLLM, 24 with the best settings, helped by repeated questions ([report](experiments/serving/results/2026-12-25-one-gpu/README.md)) | 2x default vLLM |

**The two weak spots:** generation is slow without a GPU, and retrieval misses a correct page for about 1 question in 5.

## 3. The test questions

**364 English questions, all with a reference answer and their correct pages.** They come from the public ViDoRe V3 benchmark.

| What we have | Number |
|---|---|
| Written by people / by AI | 182 / 182 |
| Involve a chart, table, infographic or image | 219 |
| Can only be answered from a visual | 21 |
| Correct pages per question | 4.8 on average, marked by people and graded |
| Reference answer length | 43 words (median) |
| For choosing settings / for final scores | 100 / 264 |

One question can involve several kinds: 97 infographics, 88 tables, 71 charts, 47 images. The same questions also exist in French, Spanish, Italian, German and Portuguese, which we don't use.

**How far can we trust the answers?** People wrote the original answers, and an AI merged them into one. I checked 50 against their pages: **3 are wrong and 3 are partly unsupported**. We leave out the 3 wrong ones, and expect even a perfect system to score about 94%. Details are in [answer_check.md](experiments/quality/answer_check.md).

**What's missing:** every question has an answer in the documents, so none directly tests whether the model admits "not in the pages". For 67 questions our search found no correct page, and we'll use those to see if it admits that or makes something up.

## 4. What happens next

**Step A. Build the database on one GPU, then tune generation there (about 5 hours, $11).**
- **First, one command builds everything on the GPU machine:** download the documents, prepare the pages and figures, make the text and image embeddings. You choose the embedding models; the image one is `tomoro-colqwen3-embed-4b` unless you change it (its licence allows business use).
- **Then the speed test.** The 3 pages for each question were already chosen by text search, so every setup gets the same ones. The GPU reads those page pictures and writes the answers.
- Simulated users ask with 1 to 128 questions going at once.
- We compare vLLM's default settings with a compressed model, smaller page pictures, reuse of pages already read, bigger reading steps, and SGLang.
- **Result:** how many users one GPU can serve, before and after tuning. At 2x or more, we go on to several GPUs.

**Step B. Improve retrieval and answers (about 4 hours, $9).**
- Merge text and image search, and replace the weak re-ranker with a stronger one, or drop it.
- Compare answer models (8B, 30B, 32B), and score the answers against the reference answers.
- **Result:** the final RAG, with measured retrieval and answer quality.

**Step C. Scale to many users (about 20 GPU hours, $45). Only if step A succeeds.**
- Run 4 GPUs, briefly 8, and send questions about the same pages to the same GPU.
- **Result:** total users served, and cost per 1,000 questions.

**Step D. Final report and demo webpage.** No GPU.

GPU hours and costs are estimates. You approve each paid step.

## 5. Who does what for step A

| # | Who | Action |
|---|---|---|
| 1 | You | Push the repo to a private GitHub repo |
| 2 | You | Start an AWS `g6e.2xlarge` and clone the repo |
| 3 | You | Run `gpu.sh setup`, then `gpu.sh start build`, then `gpu.sh start trial`, and send me the last log lines |
| 4 | Me | Check the build and the trial, and fix any problem |
| 5 | You | Run `gpu.sh start full` (up to 3 hours, in the background); copy the results and the new `rag.db` back; stop the machine |
| 6 | Me | Study the logs, compare 50 answers from the default and best setups, and tell you yes or no |

Exact commands are in [experiments/serving/README.md](experiments/serving/README.md).

## 6. Checks

- **Before the paid run:** the trial must end with "Everything worked."
- **After it:** the default setup, run at the start and again at the end, must give similar results. If not, the comparison can't be trusted.
- **Answers:** the best setup may have at most 2 more wrong answers out of 50 than the default.
- **Image embeddings:** every page has them exactly once, and searching with them finds a correct page for at least half the questions.

---

# Technical details

## 7. Architecture

**Adding documents (once)**

```
page picture --+--> page text (OCR) --> text model ----> text vectors ----+
               +--> whole picture ----> picture model -> picture vectors -+--> rag.db
               +--> figure finder ----> cut-out charts and tables --------+
```

**Answering (every time)**

```
question
  1. search     text + picture search, merged           -> 20 pages
  2. re-rank    a model reads those 20 pages' text      -> best 3 pages
  3. answer     a vision model looks at the 3 pictures  -> words + which figure to show
  4. check      our code checks pages and figures, adds links
  5. webpage    text, the chart or table, sources
```

**Serving many people**

```
users -> web server + search + rag.db -> router -> GPU 1: answer model
                                                -> GPU 2: answer model
                                                -> up to 4, briefly 8
```

Only the web server opens the database. The answer GPUs receive the page pictures inside each request, so adding a GPU never means copying the data.

## 8. Where the data is stored

**One SQLite file, `rag.db`, on the server's disk.** SQLite is a full database in a single file, with nothing to install or run.

| Table | Columns | Size |
|---|---|---|
| documents | doc_id, title | tiny |
| pages | page_id, doc_id, page_number, text, width, height, picture | 834 MB |
| figures (715) | figure_id, page_id, kind, x1, y1, x2, y2, title, caption, picture | 81 MB |
| vectors: text | model, page_id, count, dims, data | 70 MB (548,114 vectors of 64 numbers) |
| vectors: pictures | same table, different model | up to 1.9 GB (up to 1,280 vectors of 320 numbers per page) |
| info | which models and versions built this file, and when | tiny |
| **Total** | | **992 MB now, up to 2.9 GB with picture vectors** |

Text and figure sizes are measured. Picture vectors are calculated from the GPU model's stated maximum.

**How it's reused**
- **Embeddings are made once.** `model` is part of each vector's key, so a new model adds rows and never overwrites old ones. Adding documents only processes the new pages.
- **Search stays fast:** the vectors in use are loaded into memory when the server starts. Pictures are read from the file when needed.
- **Moving it:** copy one file to a new server.
- **Backup:** a copy in AWS S3 costs about $0.07 a month. Without it, the file is lost if the server's disk is deleted.

**Why not a remote database?** At 3 GB with one web server, it would add cost and a network trip to every search. If we later need several web servers or millions of pages, all database code sits in one file (`rag/store.py`), so switching to PostgreSQL changes only that file.

**Building it is one command**, `python -m rag.ingest`, on Windows or Linux. On the GPU machine, `gpu.sh start build` runs it with logs and checks.

**Test questions stay out of it.** They belong to the experiments, not the product.

## 9. Code

```
rag/                    THE PRODUCT: only what's needed to run it
  config.py             every setting: models, pages per question, picture size, server address
  store.py              the database: the only file that touches it
  ingest.py             add documents: text, figures, vectors -> rag.db
  figures.py            find and cut out charts and tables
  embed.py              text and picture vectors
  search.py             search and merge
  rerank.py             pick the best 3 pages
  answer.py             ask the vision model, check the reply
  pipeline.py           all steps together: ask(question) -> answer blocks
  web.py, page.html     the webpage

experiments/            MEASURING AND TUNING, never needed to run the product
  quality/              test questions, scoring, choosing settings
  serving/              building the database on the GPU, and GPU tuning (step A)

tests/rag, tests/experiments
```

**Two setups:** the RAG installs alone from `rag/requirements.txt`. The lab has its own: `experiments/requirements.txt` on your computer, `experiments/serving/gpu.sh setup` on the GPU machine. Each folder has a README.

**Rule:** `experiments` may use `rag`, but `rag` never uses `experiments`. A test enforces it.

**Three commands run everything:**

```
python -m rag.ingest              build rag.db
python -m rag.pipeline "question" one answer in the terminal
python -m rag.web                 the webpage
```

This step loads the FDA collection we have. Adding your own PDFs isn't included; the ingest step will take pages from any source, so it can be added later.

## 10. Input and output (done)

**Input:** `{"question": "What was the first cycle CR rate for the FY2015 cohort?"}`

**Output:** blocks that any webpage can draw in order (shortened):

```json
{"answered": true,
 "blocks": [
   {"type": "text", "text": "It was 71%.", "sources": [1]},
   {"type": "table", "image": "/figures/930-1.jpg", "title": "Other Accomplishments",
    "explanation": "The third row shows the rate.", "source": 1}],
 "sources": [{"number": 1, "page_id": 930, "document": "...", "page": 14, "image": "/pages/930.jpg"}]}
```

## 11. Models

Search scores are nDCG@10 on this data: how well the top 10 pages are ordered, 100 is perfect.

| Job | Now | On the GPU | Why |
|---|---|---|---|
| Text search | mxbai-edge-colbert 32M | Same | 62.6; an 8B model gets 62.4 |
| Picture search | None yet | tomoro-colqwen3 4B | Licence allows business use; no score on this data yet. The best published one (nemotron 3B, 67.6) is research-only |
| Re-ranking | mxbai-rerank-xsmall | zerank-2 4B | The small one looked good on the 100 tuning questions (correct page in top 3: 83% to 91%) but **did not help on the 264 final ones (78.8% to 78.0%)**, so it must be replaced or dropped in step B. zerank-2 added 11.3 points in published tests |
| Answers | Qwen3-VL-2B | Qwen3-VL-8B, compared with 30B and 32B in step B | 8B leaves the most room for users |
| Figure finder | docling-layout-heron | Same | Nearly all correct on 50 pages |

Changing a model is one line in `rag/config.py`.

## 12. The speed test in step A

Simulated users send our 364 questions, each with its 3 pages, to **one L40S running Qwen3-VL-8B**. Only the answer step is tested, because it is the slow part: 84 of 86 seconds in our first test.

**Why it could work.** One question is about 3,500 tokens, mostly page pictures, and needs about 0.5 GB of GPU memory. Calculated, not measured:

| Setup | Questions at once |
|---|---|
| Standard model | about 45 |
| + compressed model | about 60 |
| + half-size pictures | about 115 |

**One change at a time:**

| # | Change | Should improve |
|---|---|---|
| 0 | **Starting point:** vLLM with default settings | - |
| 1 | Compressed model (FP8) | More users fit |
| 2 | Page pictures at 3/4, or half size | Less to read |
| 3 | Same pages always in the same order | More reuse of pages already read |
| 4 | Reading more per step: 8,192 or 16,384 tokens instead of 2,048 | Shorter waits for the first word |
| 5 | The same setup as 3 on SGLang | Shows the better server |

Each runs with 1, 8, 16, 24, 32, 48, 64, 96 and 128 users, until it is too slow. The starting point runs again at the end, to show normal variation.

**Decision:** **yes** at 2x the users or more; **partly** at 1.3x to 2x, and you decide; **no** below 1.3x, and we don't pay for more GPUs. Answers must stay as good: at most 2 extra wrong out of 50 that I check, 25 of them about charts and tables.

## 13. What we measure

| Metric | Meaning | Target |
|---|---|---|
| **Users at once per GPU** | While meeting both speed limits below | 2x the starting point |
| Time to first word | The wait for 95% of users | under 2 s |
| Writing speed | Time per word piece after the first | under 50 ms |
| Cost per 1,000 questions | GPU cost only | half the starting point |
| Found in top 3 | A correct page reaches the answer model | 95% (now: 78.0%, or 78.8% without the re-ranker) |
| Answer correct | Agrees with the reference | 65%, about the best published system on this data |
| Right figure shown | The chart is the one that answers it | 90% |

I proposed these targets. The speed and user targets may change after the first measurement.
