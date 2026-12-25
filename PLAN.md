# The complete plan: a clean multimodal RAG, then tuned for many users on GPUs

## 1. Context and goal

People ask questions about documents full of charts and tables. The system finds the right pages, looks at them, and answers with the actual chart or table shown. **Main goal: serve as many people at once as possible on each GPU, without worse answers.**

| Stage | What | Result | GPU hours | Status |
|---|---|---|---|---|
| 1 | Data | Pages, text, figures, questions | 0 | **Done** |
| 2 | First working RAG | Question to webpage, small models | 0 | **Done** |
| 3 | Clean RAG and one database | A tidy `rag` folder and one data file | 0 | **Done** |
| 4 | **GPU tuning on one GPU** | Clear yes or no: can we serve 2x the users? | about 4 | **Next** |
| 5 | Best answer quality | Strong search and answer models | about 5 | |
| 6 | Many GPUs | 4 GPUs, briefly 8 | about 20 | Only if stage 4 says yes |
| 7 | Final report and demo | One document, code, webpage | 0 | |

**Total: about 29 GPU hours, about $65** (estimates, at $2.24 per GPU per hour). You approve each paid stage before it starts.

## 2. Architecture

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

## 3. Where the data is stored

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

**Building it needs Windows for now**, because the figure titles are read with Windows' text recognition. The GPU server simply gets the finished `rag.db`.

**Test questions stay out of it.** They belong to the experiments, not the product.

## 4. Code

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
  serving/              GPU tuning (stage 4)

tests/rag, tests/experiments
```

**Rule:** `experiments` may use `rag`, but `rag` never uses `experiments`. A test enforces it.

**Three commands run everything:**

```
python -m rag.ingest              build rag.db
python -m rag.pipeline "question" one answer in the terminal
python -m rag.web                 the webpage
```

This step loads the FDA collection we have. Adding your own PDFs isn't included; the ingest step will take pages from any source, so it can be added later.

## 5. The documents and questions

50 slide decks from the US Food and Drug Administration (FDA, which approves medicines) and 2 medical books: **2,313 pages**. For testing: **364 questions** with checked answers, 219 about a chart, table or picture. 100 are for choosing settings, 264 for final scores. Source: the public ViDoRe V3 benchmark.

## 6. Input and output (done)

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

## 7. Models

Search scores are nDCG@10 on this data: how well the top 10 pages are ordered, 100 is perfect.

| Job | Now | On the GPU | Why |
|---|---|---|---|
| Text search | mxbai-edge-colbert 32M | Same | 62.6; an 8B model gets 62.4 |
| Picture search | None yet | tomoro-colqwen3 4B | Licence allows business use; no score on this data yet. The best published one (nemotron 3B, 67.6) is research-only |
| Re-ranking | mxbai-rerank-xsmall | zerank-2 4B | Small one: correct page in top 3 rose from 83% to 91% on the 100 tuning questions. zerank-2 added 11.3 points in published tests |
| Answers | Qwen3-VL-2B | Qwen3-VL-8B, compared with 30B and 32B in stage 5 | 8B leaves the most room for users |
| Figure finder | docling-layout-heron | Same | Nearly all correct on 50 pages |

Changing a model is one line in `rag/config.py`.

## 8. Stage 4: GPU tuning on one GPU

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
| 2 | Page pictures at 3/4, then half size | Less to read |
| 3 | Same pages always in the same order | More reuse of pages already read |
| 4 | Reading long inputs in tuned pieces | Fewer pauses for other users |
| 5 | Best setup on SGLang instead of vLLM | Shows the better server |

Each runs with 1, 8, 16, 32, 64 and 128 users, until it is too slow.

**Decision:** **yes** at 2x the users or more; **partly** at 1.3x to 2x, and you decide; **no** below 1.3x, and we don't pay for more GPUs. Answers must stay as good: at most 2 extra wrong out of 50 that I check, 25 of them about charts and tables.

## 9. Stage 5: best answer quality (one GPU)

1. Make picture vectors for all pages and save them in `rag.db`.
2. Compare text, picture and merged search with the strong re-ranker. Choose on 100 questions, score on 264.
3. Compare the 8B, 30B and 32B answer models. 8B wins if it is close.
4. A strong model scores all answers; I check 50 of its decisions by hand.
5. Re-run the best stage 4 setup with the final models.

## 10. Stage 6: many GPUs

1. Run 1, 2 and 4 GPUs, then briefly 8. Does twice the GPUs give twice the users?
2. Compare normal routing with page-aware routing that already exists. Our earlier simulation, on other data, found no gain from building our own.
3. Test a rush on a few documents, and turn one GPU off to check users still get answers.

## 11. What we measure

| Metric | Meaning | Target |
|---|---|---|
| **Users at once per GPU** | While meeting both speed limits below | 2x the starting point |
| Time to first word | The wait for 95% of users | under 2 s |
| Writing speed | Time per word piece after the first | under 50 ms |
| Cost per 1,000 questions | GPU cost only | half the starting point |
| Found in top 3 | A correct page reaches the answer model | 95% (text search alone: 78.8%) |
| Answer correct | Agrees with the reference | 65%, about the best published system on this data |
| Right figure shown | The chart is the one that answers it | 90% |

I proposed these targets. The speed and user targets may change after the first measurement.

## 12. Next: prepare stage 4 (free, no GPU)

1. Save the 364 questions with their 3 pages as ready-to-send requests, made by `request_body` in `rag/answer.py`.
2. Write the simulated users, and check the timing against a fake server with known delays.
3. Write one script that runs every setup in section 8 and continues if interrupted. The starting point runs twice, to show normal variation.

## 13. What stage 4 needs

An AWS `g6e.2xlarge` (L40S 48 GB) with Ubuntu, NVIDIA drivers and 200 GB of disk, once the scripts are ready. After each session, *stop* it, don't *terminate* it: stopping keeps the disk, though AWS still charges a little for it.
