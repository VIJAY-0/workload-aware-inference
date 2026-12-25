"""Choose how to merge and re-rank on the 100 tuning questions, then score the choice on the other 264.

Rankings and re-ranker scores are saved as they are made, so an interrupted run continues where it stopped.
Run: python -m experiments.quality.search_settings choose
     python -m experiments.quality.search_settings final --picture-weight 1 --rerank-weight 2
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from rag.config import CANDIDATES, PICTURE_MODEL, RERANK_MODEL, TEXT_MODEL
from rag.embed import page_text
from rag.rerank import Reranker
from rag.search import Searcher, fuse
from rag.store import Store

from .questions import FOLDER, load
from .scoring import interval, score, summary

PICTURE_WEIGHTS = (0, 0.5, 1, 2, 4) if PICTURE_MODEL else (0,)  # against 1 for text search
RERANK_WEIGHTS = (0, 0.5, 1, 2, None)  # against 1 for the search order; None trusts the re-ranker alone


def cache(name: str, *models) -> Path:
    """Results from different models are kept in different files."""
    return FOLDER / ("-".join([name, *(m.key.split("/")[-1] for m in models if m)]) + ".jsonl")


def saved(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {r["question_id"]: r["value"] for r in map(json.loads, path.read_text().splitlines())}


def rankings(store: Store, questions: pd.DataFrame) -> dict[int, dict[str, list[int]]]:
    path = cache("rankings", TEXT_MODEL, PICTURE_MODEL)
    have = saved(path)
    todo = questions[~questions["question_id"].isin(have.keys())]
    if len(todo):
        searcher = Searcher(store)
        with path.open("a") as out:
            for q in todo.itertuples():
                have[q.question_id] = searcher.each(q.question)
                out.write(json.dumps({"question_id": q.question_id, "value": have[q.question_id]}) + "\n")
    return have


def merged(ranks: dict[str, list[int]], picture_weight: float) -> list[int]:
    return fuse([ranks["text"], ranks["picture"]], [1, picture_weight]) if picture_weight else ranks["text"]


def rerank_scores(store: Store, questions: pd.DataFrame, ranks: dict, weights: tuple) -> dict[int, dict[str, float]]:
    """The re-ranker's score for every page that any of the settings would show it."""
    path = cache("rerank", RERANK_MODEL)
    have, reranker = saved(path), Reranker()
    with path.open("a") as out:
        for q in questions.itertuples():
            known = have.get(q.question_id, {})
            wanted = {p for w in weights for p in merged(ranks[q.question_id], w)[:CANDIDATES]}
            need = sorted(wanted - {int(p) for p in known})
            if need:
                texts = [page_text(p["title"], p["text"]) for p in store.pages(need)]
                have[q.question_id] = {**known, **dict(zip(map(str, need),
                                                           reranker.scores(q.question, texts).tolist()))}
                out.write(json.dumps({"question_id": q.question_id, "value": have[q.question_id]}) + "\n")
                out.flush()
    return have


def order(ranks: dict, scores: dict[str, float], picture_weight: float, rerank_weight: float | None) -> list[int]:
    found = merged(ranks, picture_weight)
    if rerank_weight == 0:
        return found[:50]
    best = found[:CANDIDATES]
    by_score = sorted(best, key=lambda p: -scores[str(p)])
    top = by_score if rerank_weight is None else fuse([best, by_score], [1, rerank_weight])
    return top + found[CANDIDATES:50]


def choose(store: Store) -> pd.DataFrame:
    questions = load("tuning")
    ranks = rankings(store, questions)
    scores = rerank_scores(store, questions, ranks, PICTURE_WEIGHTS)
    rows = []
    for picture, rerank in itertools.product(PICTURE_WEIGHTS, RERANK_WEIGHTS):
        result = [order(ranks[i], scores[i], picture, rerank) for i in questions["question_id"]]
        rows.append({"picture weight": picture, "re-ranker weight": "only" if rerank is None else rerank,
                     **summary(questions, result)})
    return pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)


def final(store: Store, picture_weight: float, rerank_weight: float | None) -> pd.DataFrame:
    questions = load("test")
    ranks = rankings(store, questions)
    scores = rerank_scores(store, questions, ranks, (0, picture_weight))
    ids = questions["question_id"]
    systems = {"Text": [ranks[i]["text"] for i in ids],
               "Text + re-ranker": [order(ranks[i], scores[i], 0, rerank_weight) for i in ids]}
    if picture_weight:
        systems |= {"Pictures": [ranks[i]["picture"] for i in ids],
                    "Text + pictures": [merged(ranks[i], picture_weight)[:50] for i in ids],
                    "Text + pictures + re-ranker": [order(ranks[i], scores[i], picture_weight, rerank_weight)
                                                    for i in ids]}
    base = score(questions, systems["Text"])["ndcg@10"].to_numpy()
    rows = []
    for name, result in systems.items():
        low, high = interval(score(questions, result)["ndcg@10"].to_numpy() - base)
        rows.append({"system": name, **summary(questions, result), "gain over text, 95% range": f"{low} to {high}"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("choose", "final"))
    parser.add_argument("--picture-weight", type=float, default=0)
    parser.add_argument("--rerank-weight", type=float, help="leave out to trust the re-ranker alone")
    args = parser.parse_args()
    table = choose(Store()) if args.stage == "choose" else final(Store(), args.picture_weight, args.rerank_weight)
    table.to_csv(FOLDER / f"search_{args.stage}.csv", index=False)
    print(table.to_string(index=False))
