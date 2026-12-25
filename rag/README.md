# The RAG

Asks a question, finds the right pages, and answers in words together with the chart or table that shows it. It works without the lab (`experiments/`).

## Set up

Needs Python 3.12 and an answer model behind an OpenAI-style API. The default is [Ollama](https://ollama.com) on the same computer. Run everything from the repo's main folder.

Windows:

```
python -m venv .venv
.venv\Scripts\pip install -r rag/requirements.txt
ollama pull qwen3-vl:2b-instruct-q4_K_M
```

On Linux, use `.venv/bin/` instead of `.venv\Scripts\`.

## Build the database

```
.venv\Scripts\python -m rag.ingest
```

It does everything, and continues where it stopped if interrupted:

1. Downloads the documents (718 MB) and adds their pages and text
2. Finds the charts, pictures and tables, and reads their titles
3. Makes the text embeddings
4. Makes the image embeddings, if you chose a model for them

**Use a GPU machine for this.** On an ordinary PC it takes hours, and the image models don't fit. There, copy an existing `rag.db` into `data/` instead.

## Choose the embedding models

| Variable | Default | Choices |
|---|---|---|
| `RAG_TEXT_MODEL` | `edge-colbert` | `edge-colbert`, or any other multi-vector model as `name@revision` |
| `RAG_PICTURE_MODEL` | `none` | `none`, `tomoro-4b`, `tomoro-8b`, or `name@revision` |

Set the same choice when you build the database and when you run the RAG. A new model adds its embeddings next to the old ones, so you can compare them. The list is in `config.py`; a model that comes with its own code has to be added there.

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
