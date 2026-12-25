"""Find pages by their text and by how they look, and merge the two."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import PICTURE_MODEL, PICTURE_WEIGHT, SEARCH_DEPTH, TEXT_MODEL
from .embed import Embedder
from .store import Store


class VectorIndex:
    """Each question word takes its best match on a page; a page's score is the sum of those."""

    def __init__(self, page_of: np.ndarray, vectors: np.ndarray) -> None:
        by_page = np.argsort(page_of, kind="stable")
        self.vectors = vectors[by_page]
        self.pages, self.starts = np.unique(page_of[by_page], return_index=True)

    def top(self, question: np.ndarray, k: int) -> list[int]:
        match = self.vectors @ question.T.astype(np.float32)
        scores = np.maximum.reduceat(match, self.starts, axis=0).sum(axis=1)
        return self.pages[np.argsort(-scores, kind="stable")[:k]].tolist()


def fuse(rankings: Sequence[Sequence[int]], weights: Sequence[float], constant: int = 60) -> list[int]:
    """Merge by position, because scores from different models can't be compared."""
    total: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, page in enumerate(ranking, 1):
            total[page] = total.get(page, 0) + weight / (constant + position)
    return sorted(total, key=lambda page: (-total[page], page))


class Searcher:
    def __init__(self, store: Store) -> None:
        models = {"text": TEXT_MODEL, "picture": PICTURE_MODEL}
        self.models = {kind: Embedder(model) for kind, model in models.items() if model}
        self.indexes = {kind: VectorIndex(*store.vectors(models[kind].key)) for kind in self.models}

    def each(self, question: str) -> dict[str, list[int]]:
        """One ranking per kind of search."""
        return {kind: self.indexes[kind].top(model.question(question), SEARCH_DEPTH)
                for kind, model in self.models.items()}

    def search(self, question: str) -> list[int]:
        rankings = self.each(question)
        if len(rankings) == 1:
            return rankings["text"]
        return fuse([rankings["text"], rankings["picture"]], [1, PICTURE_WEIGHT])[:SEARCH_DEPTH]
