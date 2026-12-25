"""Score a ranking of pages against the graded relevant pages."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd


def ndcg(ranking: Sequence[int], relevance: dict[int, int], k: int = 10) -> float:
    """1.0 when the most relevant pages come first; lower pages count for less."""
    gain = sum(relevance.get(p, 0) / math.log2(i + 2) for i, p in enumerate(ranking[:k]))
    best = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevance.values(), reverse=True)[:k]))
    return gain / best


def found(ranking: Sequence[int], relevance: dict[int, int], k: int) -> float:
    """Whether at least one relevant page is in the first k."""
    return float(any(p in relevance for p in ranking[:k]))


def recall(ranking: Sequence[int], relevance: dict[int, int], k: int) -> float:
    """Share of the relevant pages that are in the first k."""
    return len(set(ranking[:k]) & relevance.keys()) / len(relevance)


def score(questions: pd.DataFrame, rankings: Sequence[Sequence[int]]) -> pd.DataFrame:
    """One row per question."""
    rows = []
    for (_, q), ranking in zip(questions.iterrows(), rankings, strict=True):
        relevance = dict(zip(q["relevant_pages"], q["relevance"]))
        rows.append({"ndcg@10": ndcg(ranking, relevance), "found@3": found(ranking, relevance, 3),
                     "recall@5": recall(ranking, relevance, 5), "recall@50": recall(ranking, relevance, 50)})
    return pd.DataFrame(rows, index=questions.index)


def summary(questions: pd.DataFrame, rankings: Sequence[Sequence[int]]) -> dict[str, float]:
    scores = score(questions, rankings)
    out = scores.mean().to_dict()
    out["ndcg@10 visual"] = scores.loc[questions["visual"], "ndcg@10"].mean()
    out["ndcg@10 text"] = scores.loc[~questions["visual"], "ndcg@10"].mean()
    return {k: round(100 * float(v), 1) for k, v in out.items()}


def interval(difference: np.ndarray, repeats: int = 10_000) -> tuple[float, float]:
    """95% range for the mean difference between two methods on the same questions (bootstrap)."""
    rng = np.random.default_rng(0)
    means = difference[rng.integers(0, len(difference), (repeats, len(difference)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return round(100 * low, 1), round(100 * high, 1)
