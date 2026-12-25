# The optimising lab

Measures the RAG and finds better settings. The RAG never needs it; a test checks that.

| Part | What it's for | Runs on | Set up |
|---|---|---|---|
| `quality/` | Does search find the right pages? | Your computer | See below |
| `serving/` | How many people can one GPU serve? Also makes the image embeddings | The GPU machine | [`gpu.sh setup`](serving/README.md) does everything |

The way back to the RAG is short: a setting that wins here is changed in `rag/config.py`, or on the answer server.

## Set up on your computer

This also installs the RAG. Run it from the repo's main folder; it needs `data/rag.db`.

```
python -m venv .venv
.venv\Scripts\pip install -r experiments/requirements.txt

.venv\Scripts\python -m experiments.quality.questions               # download the test questions (once)
.venv\Scripts\python -m pytest                                      # all tests
.venv\Scripts\python -m experiments.quality.search_settings choose  # compare search settings
```
