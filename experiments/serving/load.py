"""Simulated users: each asks a question, waits for the full answer, then at once asks the next one.

Real people pause to read, so one simulated user stands for several real ones.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Mapping, Sequence

import aiohttp
import numpy as np

RAMP = 10  # seconds over which users arrive; questions asked in this time are saved but not counted
TIMEOUT = aiohttp.ClientTimeout(total=180)


async def ask(session: aiohttp.ClientSession, url: str, body: bytes) -> dict:
    """One question, with the time of every piece of the answer. Failures are recorded, not raised."""
    row = {"start": time.time(), "error": None, "answer": "", "finish": None, "prompt_tokens": 0,
           "answer_tokens": 0, "reused_tokens": 0}
    began, times = time.perf_counter(), []
    try:
        async with session.post(f"{url}/v1/chat/completions", data=body,
                                headers={"Content-Type": "application/json"}) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
            async for line in response.content:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    raise RuntimeError(str(event["error"])[:300])
                for choice in event.get("choices") or []:
                    piece = choice["delta"].get("content")
                    if piece:
                        times.append(time.perf_counter() - began)
                        row["answer"] += piece
                    row["finish"] = choice.get("finish_reason") or row["finish"]
                usage = event.get("usage")
                if usage:
                    row["prompt_tokens"], row["answer_tokens"] = usage["prompt_tokens"], usage["completion_tokens"]
                    row["reused_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if not times or not row["finish"]:
            raise RuntimeError("The answer was empty or cut off")
        row["first_word"] = times[0]
        row["per_token"] = (times[-1] - times[0]) / max(1, row["answer_tokens"] - 1)
        row["longest_pause"] = float(max(np.diff(times), default=0.0))
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, KeyError) as problem:
        row["error"] = f"{type(problem).__name__}: {problem}"
    row["total"] = time.perf_counter() - began
    return row


def connect() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(timeout=TIMEOUT, connector=aiohttp.TCPConnector(limit=0))


async def level(url: str, bodies: Mapping[int, bytes], users: int, seconds: float, ramp: float = RAMP) -> list[dict]:
    """Keep `users` questions going at once. Every setup gets the same questions for the same number of users."""
    ids, rows = sorted(bodies), []
    began = time.time()

    async def user(number: int) -> None:
        pick = random.Random(f"{users}-{number}")
        await asyncio.sleep(ramp * number / users)
        while time.time() < began + ramp + seconds:
            question_id = pick.choice(ids)
            row = await ask(session, url, bodies[question_id])
            rows.append({"question_id": question_id, "user": number,
                         "counted": began + ramp <= row["start"] < began + ramp + seconds, **row})
            if row["error"]:
                await asyncio.sleep(0.5)  # don't flood a server that is refusing questions

    async with connect() as session:
        await asyncio.gather(*(user(n) for n in range(users)))
    return rows


async def each_once(url: str, bodies: Mapping[int, bytes], users: int) -> list[dict]:
    """Every question once, to compare the answers of different setups."""
    slots = asyncio.Semaphore(users)

    async def one(question_id: int) -> dict:
        async with slots:
            return {"question_id": question_id, **await ask(session, url, bodies[question_id])}

    async with connect() as session:
        return await asyncio.gather(*(one(q) for q in sorted(bodies)))


def spread(values: Sequence[float], digits: int = 4) -> dict[str, float]:
    return {name: round(float(np.percentile(values, p)), digits) for name, p in (("p50", 50), ("p95", 95), ("p99", 99))}


def summarise(rows: Sequence[dict], start: float, seconds: float) -> dict:
    """`start` is when counting began. Speed counts what was finished inside the counted time."""
    counted = [r for r in rows if r["counted"]]
    good = [r for r in counted if not r["error"]]
    finished = [r for r in rows if not r["error"] and start <= r["start"] + r["total"] < start + seconds]
    out = {"questions": len(counted), "errors": len(counted) - len(good),
           "first_error": next((r["error"] for r in counted if r["error"]), None),
           "answers_per_minute": round(60 * len(finished) / seconds, 2),
           "answer_tokens_per_second": round(sum(r["answer_tokens"] for r in finished) / seconds, 1)}
    if good:
        out |= {name: spread([r[name] for r in good])
                for name in ("first_word", "per_token", "longest_pause", "total")}
        prompt = sum(r["prompt_tokens"] for r in good)
        out |= {"prompt_tokens": round(prompt / len(good)),
                "answer_tokens": round(sum(r["answer_tokens"] for r in good) / len(good)),
                "cut_off": sum(r["finish"] == "length" for r in good),
                "reused": round(sum(r["reused_tokens"] for r in good) / max(1, prompt), 4)}
    return out
