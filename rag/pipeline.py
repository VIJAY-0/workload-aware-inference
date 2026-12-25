"""All steps together: search, pick the best pages, answer.

Run: python -m rag.pipeline "What was the first cycle CR rate for the FY2015 cohort?"
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .answer import answer
from .config import CANDIDATES, PAGES
from .embed import page_text
from .rerank import Reranker
from .search import Searcher
from .store import Store


class Rag:
    def __init__(self) -> None:
        self.store = Store()
        self.searcher = Searcher(self.store)
        self.reranker = Reranker()

    def find(self, question: str) -> tuple[list[dict], dict[str, float]]:
        """The best pages, and the seconds each step took."""
        start = time.perf_counter()
        candidates = self.store.pages(self.searcher.search(question)[:CANDIDATES])
        searched = time.perf_counter()
        scores = self.reranker.scores(question, [page_text(p["title"], p["text"]) for p in candidates])
        best = [candidates[i] for i in np.argsort(-scores, kind="stable")[:PAGES]]
        return best, {"search": round(searched - start, 2), "re-rank": round(time.perf_counter() - searched, 2)}

    def ask(self, question: str) -> dict:
        pages, seconds = self.find(question)
        start = time.perf_counter()
        result = answer(question, pages, self.store.page_picture)
        return {**result, "seconds": {**seconds, "answer": round(time.perf_counter() - start, 2)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    print(json.dumps(Rag().ask(parser.parse_args().question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
