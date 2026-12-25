# The RAG

Asks a question, finds the right pages, and answers in words together with the chart or table that shows it. It works without the lab (`experiments/`).

## Set up

Needs Python 3.12, `data/rag.db`, and an answer model behind an OpenAI-style API. The default is [Ollama](https://ollama.com) on the same computer. Run everything from the repo's main folder.

Windows:

```
python -m venv .venv
.venv\Scripts\pip install -r rag/requirements.txt
ollama pull qwen3-vl:2b-instruct-q4_K_M
```

On Linux, use `.venv/bin/` instead of `.venv\Scripts\`.

**The database:** copy an existing `rag.db` into `data/`, or build it with `python -m rag.ingest` (Windows only, because it reads figure titles with Windows' text recognition).

## Run

```
.venv\Scripts\python -m rag.web                  # webpage at http://localhost:8000
.venv\Scripts\python -m rag.pipeline "question"  # one answer in the terminal
```

## Settings

All are in `config.py`. These can also be set as environment variables:

| Variable | Meaning |
|---|---|
| `RAG_URL` | The answer server, such as `http://<gpu-machine>:8000/v1` |
| `RAG_MODEL` | The answer model's name on that server |
| `RAG_KEY` | Its key, if it needs one |
| `RAG_DATABASE` | Where the database is, if not `data/rag.db` |
