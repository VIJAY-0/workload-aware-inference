"""Save the questions with the pages found for them, so the GPU machine needs no search models.

Run on the PC: python -m experiments.serving.make_workload
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.pipeline import Rag

from ..quality.questions import load

WORKLOAD = Path(__file__).with_name("workload.json")


def main() -> None:
    rag, rows = Rag(), []
    for q in load().itertuples():
        pages, _ = rag.find(q.question)
        rows.append({"question_id": q.question_id, "question": q.question, "reference": q.answer,
                     "visual": bool(q.visual), "split": q.split, "pages": [p["page_id"] for p in pages],
                     "relevant_pages": [int(p) for p in q.relevant_pages]})
        if len(rows) % 50 == 0:
            print(f"{len(rows)} questions", flush=True)
    WORKLOAD.write_text(json.dumps(rows, indent=0, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
