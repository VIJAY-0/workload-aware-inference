"""The 364 English test questions with their correct pages. They never enter the product's database.

Run once: python -m experiments.quality.questions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rag.config import DATA
from rag.ingest import dataset_file
from rag.store import Store

FOLDER = DATA / "quality"
TUNING = 100  # settings are chosen on these; reported scores come from the rest
VISUAL = {"Chart", "Infographic", "Image", "Table"}


def build(page_ids: dict[tuple[str, int], int]) -> pd.DataFrame:
    def table(name: str, **options) -> pd.DataFrame:
        return pd.read_parquet(dataset_file(name), **options)

    # The dataset has its own page numbers, so translate them through document and page.
    corpus = pd.concat(table(f"corpus/test-0000{part}-of-00002.parquet",
                             columns=["corpus_id", "doc_id", "page_number_in_doc"]) for part in range(2))
    ours = {int(c): page_ids[d, int(n) + 1] for c, d, n in corpus.itertuples(index=False)}
    queries = table("queries/test-00000-of-00001.parquet")
    queries = queries[queries["language"] == "english"]
    relevant = {q: ([ours[int(c)] for c in g["corpus_id"]], g["score"].astype(int).tolist())
                for q, g in table("qrels/test-00000-of-00001.parquet").groupby("query_id")}
    out = pd.DataFrame({
        "question_id": queries["query_id"].astype(int),
        "question": queries["query"],
        "answer": queries["answer"],
        "evidence": [sorted(c) for c in queries["content_type"]],
        "visual": [bool(VISUAL & set(c)) for c in queries["content_type"]],
        "relevant_pages": [relevant[q][0] for q in queries["query_id"]],
        "relevance": [relevant[q][1] for q in queries["query_id"]],
    }).sort_values("question_id", ignore_index=True)
    out["split"] = "test"
    out.loc[np.random.default_rng(0).permutation(len(out))[:TUNING], "split"] = "tuning"
    return out


def load(split: str | None = None) -> pd.DataFrame:
    questions = pd.read_parquet(FOLDER / "questions.parquet")
    return questions[questions["split"] == split] if split else questions


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    questions = build(Store().page_ids())
    questions.to_parquet(FOLDER / "questions.parquet", index=False)
    print(f"{len(questions)} questions, {questions['visual'].sum()} about something visual")
