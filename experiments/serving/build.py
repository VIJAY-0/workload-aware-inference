"""Build rag.db from nothing, then check it: download, prepare, embed, and search with the image embeddings.

Whatever is already there is skipped, so a stopped build continues. Started by gpu.sh, as part of run.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from rag import ingest
from rag.config import PICTURE_MODEL, SEARCH_DEPTH
from rag.embed import Embedder
from rag.search import VectorIndex
from rag.store import Store

log = logging.getLogger("run")


def words(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def check_titles(store: Store) -> None:
    """Figure titles are read from the picture; most should also appear in the page's text."""
    pages = [p for p in store.pages(sorted(store.page_ids().values())) if p["figures"] and p["figures"][0]["title"]]
    good = sum(words(p["figures"][0]["title"]) in words(p["text"]) for p in pages)
    log.info("  figure titles that match the page's text: %d of %d", good, len(pages))


def check_pictures(store: Store, folder: Path, workload: list[dict]) -> None:
    page_of, vectors = store.vectors(PICTURE_MODEL.key)
    if not np.isfinite(vectors).all():
        raise RuntimeError("Some image embeddings are not numbers")
    index, embedder, right = VectorIndex(page_of, vectors), Embedder(PICTURE_MODEL), 0
    with (folder / "rankings.jsonl").open("w", encoding="utf-8") as file:
        for q in workload:
            ranking = index.top(embedder.question(q["question"]), SEARCH_DEPTH)
            right += any(p in q["relevant_pages"] for p in ranking[:3])
            file.write(json.dumps({"question_id": q["question_id"], "value": {"picture": ranking}}) + "\n")
    log.info("  searching by image: a correct page is in the first 3 for %d of %d questions", right, len(workload))
    if right < len(workload) / 2:
        raise RuntimeError("Image search finds too few correct pages, so the image embeddings can't be trusted")


def build(folder: Path, workload: list[dict]) -> None:
    store = Store(create=True)
    ingest.build(store)
    for text in store.summary().splitlines():
        log.info("  %s", text)
    check_titles(store)
    if PICTURE_MODEL:
        check_pictures(store, folder, workload)
