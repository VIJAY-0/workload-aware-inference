# Multimodal RAG, tuned for many users

Ask a question about documents full of charts and tables. The system finds the right pages, looks at them, and answers in words together with the chart or table that shows it.

The goal is to serve as many people at once as possible on each GPU, without worse answers. The full plan is in [PLAN.md](PLAN.md).

**Latest result:** better settings let one GPU serve an estimated 2x as many people as the default (3x measured, helped by repeated questions), and the answers look just as good. See the [report](experiments/serving/results/2026-12-25-one-gpu/README.md).

## Two parts, each with its own setup

| Part | What it does | Set up and run |
|---|---|---|
| **The RAG** (`rag/`) | Answers questions | [rag/README.md](rag/README.md) |
| **The optimising lab** (`experiments/`) | Measures the RAG and tunes the GPU | [experiments/README.md](experiments/README.md) |

The lab uses the RAG, never the other way round. Both read the same database, `data/rag.db`, which isn't in git: build it with `python -m rag.ingest`, or copy it.

## How it works

```
question -> search -> 20 pages -> re-rank -> 3 pages -> vision model looks at them -> answer + chart
```

Documents are prepared once: page pictures, page text, cut-out figures and search vectors all go into one SQLite file, `data/rag.db`.

## Data

50 slide decks from the US Food and Drug Administration and 2 medical books, 2,313 pages, from the [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals) benchmark.
