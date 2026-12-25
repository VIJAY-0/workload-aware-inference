# Multimodal RAG, tuned for many users

Ask a question about documents full of charts and tables. The system finds the right pages, looks at them, and answers in words together with the chart or table that shows it.

The goal is to serve as many people at once as possible on each GPU, without worse answers. The full plan is in [PLAN.md](PLAN.md).

## How it works

```
question -> search -> 20 pages -> re-rank -> 3 pages -> vision model looks at them -> answer + chart
```

Documents are prepared once: page pictures, page text, cut-out figures and search vectors all go into one SQLite file, `data/rag.db`.

## Run it

Needs Python 3.12 and an answer model behind an OpenAI-style API. The default is [Ollama](https://ollama.com) on the same computer.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
ollama pull qwen3-vl:2b-instruct-q4_K_M

.venv\Scripts\python -m rag.ingest               # build data/rag.db (Windows only)
.venv\Scripts\python -m rag.pipeline "question"  # one answer in the terminal
.venv\Scripts\python -m rag.web                  # webpage at http://localhost:8000
```

On another computer, copy `data/rag.db` instead of building it. To use another answer server, set `RAG_URL` and `RAG_MODEL`.

## Where things are

| Folder | Contents |
|---|---|
| `rag/` | The product. Settings are in `config.py`; only `store.py` touches the database |
| `experiments/quality/` | Test questions, scoring, and choosing search settings. [How reliable the answers are](experiments/quality/answer_check.md) |
| `experiments/serving/` | GPU tuning and image embeddings: [how to run it](experiments/serving/README.md) |
| `tests/` | `python -m pytest` |

`experiments` uses `rag`, never the other way round.

## Data

50 slide decks from the US Food and Drug Administration and 2 medical books, 2,313 pages, from the [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals) benchmark.
