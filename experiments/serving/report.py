"""Turn a run's files into summary.csv and report.md. Run again at any time:
python -m experiments.serving.report data/serving/runs/full
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from .setups import FIRST_WORD_LIMIT, PRICE, SETUPS, TOKEN_LIMIT


def fast_enough(r: dict) -> bool:
    return (r["questions"] > 0 and r["errors"] == 0 and r["first_word"]["p95"] <= FIRST_WORD_LIMIT
            and r["per_token"]["p95"] <= TOKEN_LIMIT)


def cost(r: dict) -> float | None:
    """Dollars of GPU time for 1,000 answers."""
    return round(PRICE / (60 * r["answers_per_minute"]) * 1000, 3) if r["answers_per_minute"] else None


def line(r: dict) -> str:
    if "first_word" not in r:
        return f"no answers; {r['first_error']}"
    return (f"first word {r['first_word']['p95']:.2f} s, {1000 * r['per_token']['p95']:.0f} ms per token (95%), "
            f"{r['answers_per_minute']:.0f} answers/min, GPU {r['gpu_busy_percent']:.0f}% busy, "
            f"{100 * r['reused']:.0f}% reused, {r['errors']} errors: {'OK' if fast_enough(r) else 'TOO SLOW'}")


def most_users(steps: list[dict]) -> dict | None:
    """The last step before the first one that was too slow."""
    best = None
    for r in sorted(steps, key=lambda r: r["users"]):
        if not fast_enough(r):
            break
        best = r
    return best


def steps_of(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("users_*/summary.json"))]


def write(folder: Path) -> None:
    runs = [(s, steps_of(folder / s.name)) for s in SETUPS]
    runs = [(s, steps) for s, steps in runs if steps]
    flat = []
    for setup, steps in runs:
        for r in steps:
            row = {"setup": setup.name, "fast_enough": fast_enough(r), "cost_per_1000": cost(r)}
            for key, value in r.items():
                row |= {f"{key}_{p}": v for p, v in value.items()} if isinstance(value, dict) else {key: value}
            flat.append(row)
    if not flat:
        return
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, list(dict.fromkeys(k for row in flat for k in row)))
        out.writeheader()
        out.writerows(flat)

    start = next((most_users(steps) for s, steps in runs if s is SETUPS[0]), None)
    text = ["# GPU test results", "",
            f"Limits, for 95% of questions: first word within {FIRST_WORD_LIMIT:g} s, then {1000 * TOKEN_LIMIT:g} ms per "
            "word piece, with no errors.", "",
            "| Setup | What changed | Most users at once | Against the start | Answers a minute | Cost per 1,000 | "
            "Reading reused |", "|---|---|---|---|---|---|---|"]
    for setup, steps in runs:
        best = most_users(steps)
        if best is None:
            text.append(f"| {setup.name} | {setup.changes} | none within the limits | - | - | - | - |")
            continue
        against = f"{best['users'] / start['users']:.1f}x" if start else "-"
        text.append(f"| {setup.name} | {setup.changes} | {best['users']} | {against} | "
                    f"{best['answers_per_minute']:.0f} | ${cost(best):.2f} | {100 * best['reused']:.0f}% |")
    for setup, steps in runs:
        text += ["", f"## {setup.name}", "", *(f"- {r['users']} users: {line(r)}" for r in steps)]
    (folder / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
