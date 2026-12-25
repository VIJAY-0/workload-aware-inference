"""Make the image embeddings of every page, save them in rag.db, and check them by searching with them.

Pages that already have them are skipped, so a stopped run continues. Started by gpu.sh, as part of run.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from rag.config import SEARCH_DEPTH, Model
from rag.embed import Embedder
from rag.ingest import add_vectors
from rag.search import VectorIndex
from rag.store import Store

MODEL = Model("TomoroAI/tomoro-colqwen3-embed-4b", "13517a29e8c5e408f7f2684337ed407df3acb212", custom_code=True)
TRIAL_PAGES = 8
log = logging.getLogger("run")


def trial_questions(workload: list[dict]) -> list[dict]:
    """Questions about one page only, each about a different page."""
    by_page = {q["relevant_pages"][0]: q for q in workload if len(q["relevant_pages"]) == 1}
    return list(by_page.values())[:TRIAL_PAGES]


def embed(folder: Path, workload: list[dict], trial: bool) -> None:
    store, embedder = Store(), Embedder(MODEL)
    questions = trial_questions(workload) if trial else workload
    only = [q["relevant_pages"][0] for q in questions] if trial else None
    add_vectors(store, MODEL, "picture", embedder, only)

    page_of, vectors = store.vectors(MODEL.key)
    if trial:
        keep = np.isin(page_of, only)
        page_of, vectors = page_of[keep], vectors[keep]
    if not np.isfinite(vectors).all():
        raise RuntimeError("Some image embeddings are not numbers")
    index = VectorIndex(page_of, vectors)
    first = 1 if trial else 3  # among 8 pages, being in the first 3 would say little
    right = 0
    with (folder / "rankings.jsonl").open("w", encoding="utf-8") as file:
        for q in questions:
            ranking = index.top(embedder.question(q["question"]), SEARCH_DEPTH)
            right += any(p in q["relevant_pages"] for p in ranking[:first])
            file.write(json.dumps({"question_id": q["question_id"], "value": {"picture": ranking}}) + "\n")
    log.info("  searching %d pages by image: a correct page is in the first %d for %d of %d questions",
             len(index.pages), first, right, len(questions))
    for text in store.summary().splitlines():
        log.info("  %s", text)
    if right < len(questions) / 2:
        raise RuntimeError("Image search finds too few correct pages, so the image embeddings can't be trusted")
