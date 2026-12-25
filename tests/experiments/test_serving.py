import asyncio
import csv
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from aiohttp import web

from experiments.serving import build, gpu_log, report, run
from experiments.serving.load import each_once, level, summarise
from experiments.serving.setups import SETUPS
from rag import ingest
from rag.config import Model
from rag.store import Store

FIRST, GAP, PIECES = 0.3, 0.02, 6


async def chat(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    if body.get("fail") == "refuse":
        return web.Response(status=500, text="no")
    response = web.StreamResponse()
    await response.prepare(request)

    async def send(event: dict) -> None:
        await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")

    await asyncio.sleep(FIRST)
    await send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
    for n in range(PIECES):
        if n:
            await asyncio.sleep(GAP)
        if body.get("fail") == "cut" and n == 2:
            return response
        await send({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop" if n == PIECES - 1 else None}]})
    await send({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": PIECES,
                                         "prompt_tokens_details": {"cached_tokens": 40}}})
    await response.write(b"data: [DONE]\n\n")
    return response


async def with_server(action):
    """Runs `action(url)` against a fake server whose delays are known."""
    app, calls = web.Application(), []

    async def other(request):
        calls.append(request.path)
        return web.Response(text='vllm:kv_cache_usage_perc{engine="0"} 0.5\n')

    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_route("*", "/{path:.*}", other)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        return await action(f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"), calls
    finally:
        await runner.cleanup()


def test_timing_matches_a_server_with_known_delays():
    rows, _ = asyncio.run(with_server(lambda url: each_once(url, {n: b"{}" for n in range(8)}, 8)))
    for row in rows:
        assert row["error"] is None and row["answer"] == "x" * PIECES
        assert row["first_word"] == pytest.approx(FIRST, abs=0.1)
        assert row["per_token"] == pytest.approx(GAP, abs=0.02)
        assert (row["prompt_tokens"], row["answer_tokens"], row["reused_tokens"]) == (100, PIECES, 40)


def test_failures_are_recorded_not_hidden():
    bodies = {1: b'{"fail": "refuse"}', 2: b'{"fail": "cut"}', 3: b"{}"}
    rows, _ = asyncio.run(with_server(lambda url: each_once(url, bodies, 3)))
    assert [bool(r["error"]) for r in rows] == [True, True, False]
    assert "HTTP 500" in rows[0]["error"]


def test_users_ask_again_at_once_and_get_the_same_questions_every_time():
    bodies = {n: b"{}" for n in range(20)}

    async def twice(url):
        return [await level(url, bodies, 4, 1.5, ramp=0.4) for _ in range(2)]

    (first, second), _ = asyncio.run(with_server(twice))
    asked = [{u: [r["question_id"] for r in rows if r["user"] == u][:2] for u in range(4)} for rows in (first, second)]
    assert asked[0] == asked[1] and all(len(q) == 2 for q in asked[0].values())
    assert not all(r["counted"] for r in first) and any(r["counted"] for r in first)


def row(**changes):
    return {"counted": True, "error": None, "start": 10, "total": 2, "first_word": 1.0, "per_token": 0.01,
            "longest_pause": 0.1, "prompt_tokens": 100, "answer_tokens": 10, "reused_tokens": 50, "finish": "stop",
            **changes}


def test_summary_by_hand():
    rows = [row(), row(start=68, total=5), row(error="x"), row(counted=False, start=9)]
    out = summarise(rows, start=10, seconds=60)
    # Finished inside the minute: the first, and the uncounted one that ended at 11.
    assert (out["questions"], out["errors"], out["answers_per_minute"], out["reused"]) == (3, 1, 2.0, 0.5)


def step(users, first_word=1.0, errors=0):
    return {"users": users, "questions": 9, "errors": errors, "first_word": {"p95": first_word},
            "per_token": {"p95": 0.02}, "answers_per_minute": 100}


def test_most_users_stops_at_the_first_slow_step():
    assert report.most_users([step(1), step(8), step(16, 2.5), step(24)])["users"] == 8
    assert report.most_users([step(1, errors=1)]) is None
    assert report.cost(step(8)) == pytest.approx(2.24 / 6000 * 1000, abs=0.001)


def test_server_numbers_are_added_up():
    text = ('# HELP x\nvllm:num_requests_running{engine="0"} 3.0\nvllm:prompt_tokens_total{a="1"} 5\n'
            'vllm:prompt_tokens_total{a="2"} 7\nvllm:e2e_bucket{le="1"} 9\nother 1\n')
    assert run.parse_metrics(text) == {"vllm:num_requests_running": 3, "vllm:prompt_tokens_total": 12}


def test_setups_are_distinct_and_start_from_the_default():
    assert len({s.name for s in SETUPS}) == len(SETUPS)
    first, last = SETUPS[0], SETUPS[-1]
    assert first.server() == last.server() and (first.side, first.same_order) == (last.side, last.same_order)


def test_gpu_log_keeps_its_pace(tmp_path, monkeypatch):
    names = ("nvmlInit", "nvmlDeviceGetHandleByIndex", "nvmlDeviceGetTemperature", "nvmlDeviceGetClockInfo",
             "nvmlDeviceGetCurrentClocksThrottleReasons", "nvmlDeviceGetPowerUsage")
    fake = SimpleNamespace(NVML_TEMPERATURE_GPU=0, NVML_CLOCK_SM=1, NVML_CLOCK_MEM=2,
                           nvmlDeviceGetUtilizationRates=lambda gpu: SimpleNamespace(gpu=90, memory=40),
                           nvmlDeviceGetMemoryInfo=lambda gpu: SimpleNamespace(used=2**30),
                           **{n: lambda *a: 1000 for n in names})
    monkeypatch.setattr(gpu_log, "nv", fake)
    monkeypatch.setattr(gpu_log.signal, "signal", lambda *a: None)
    sleep, count = gpu_log.time.sleep, iter(range(20))

    def nap(seconds):
        if next(count, None) is None:
            raise KeyboardInterrupt
        sleep(seconds)

    monkeypatch.setattr(gpu_log, "time", SimpleNamespace(time=gpu_log.time.time, monotonic=gpu_log.time.monotonic,
                                                         sleep=nap))
    with pytest.raises(KeyboardInterrupt):
        gpu_log.main(str(tmp_path / "gpu.csv"))
    rows = list(csv.DictReader((tmp_path / "gpu.csv").open()))
    assert set(rows[0]) == set(gpu_log.COLUMNS) and rows[0]["gpu_memory_mb"] == "1024"
    seconds = float(rows[-1]["time"]) - float(rows[0]["time"])
    assert seconds / (len(rows) - 1) == pytest.approx(0.1, abs=0.02)


def test_a_whole_run_saves_everything_and_continues(tmp_path, monkeypatch):
    """The real runner, with a fake server and fake GPU readings."""
    started = []

    @contextmanager
    def fake_server(setup, folder):
        started.append(setup.name)
        if setup.name == "1-compressed":
            raise RuntimeError("would not start")
        (folder / "server.log").write_text("log")
        yield

    @contextmanager
    def fake_gpu(folder):
        with (folder / "gpu.csv").open("w", newline="") as file:
            out = csv.writer(file)
            out.writerow(gpu_log.COLUMNS)
            now = run.time.time()
            out.writerows([now + n / 10, *[50] * (len(gpu_log.COLUMNS) - 1)] for n in range(600))
        yield

    async def measure(*args):
        async def action(url):
            monkeypatch.setattr(run, "URL", url)
            await real_measure(*args)

        await with_server(action)

    real_measure = run.measure
    monkeypatch.setattr(run, "measure", measure)
    monkeypatch.setattr(run, "server", fake_server)
    monkeypatch.setattr(run, "gpu_log", fake_gpu)
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "RAMP", 0.2)
    monkeypatch.setattr(run, "level", lambda url, bodies, users, seconds: level(url, bodies, users, seconds, 0.2))
    monkeypatch.setattr(run, "Store", lambda: None)
    monkeypatch.setattr(run, "make_bodies", lambda *a: {1: b"{}", 2: b"{}"})
    folder = tmp_path / "serving" / "runs" / "test"
    folder.mkdir(parents=True)

    setups = [SETUPS[0], SETUPS[1]]
    assert run.run("test", setups, (1, 2), 1, []) == ["1-compressed"]  # and it went on
    good, bad = folder / SETUPS[0].name, folder / SETUPS[1].name
    assert {p.name for p in good.iterdir()} == {"setup.json", "gpu.csv", "server.log", "server_metrics.jsonl",
                                                "answers.jsonl", "users_001", "users_002", "done"}
    result = json.loads((good / "users_002" / "summary.json").read_text())
    assert result["errors"] == 0 and result["questions"] >= 2 and result["gpu_busy_percent"] == 50
    assert not (bad / "done").exists()
    assert "| 0-default | Starting point: vLLM with default settings | 2 | 1.0x |" in (folder / "report.md").read_text()
    assert run.run("test", setups[:1], (1, 2), 1, []) == [] and started == ["0-default", "1-compressed"]


class FakeEmbedder:
    """Page and question n both point in direction n, so question n must find page n."""

    broken = False

    def __init__(self, model):
        pass

    def pages(self, inputs, batch):
        return [np.eye(20)[[0 if self.broken or isinstance(i, str) else i.width - 1]] for i in inputs]

    def question(self, text):
        return np.eye(20)[[int(text)]]


def test_a_build_makes_everything_and_checks_the_image_embeddings(tmp_path, monkeypatch):
    def pages():
        for n in range(12):
            yield ingest.Page("d", n + 1, "", lambda n=n: Image.new("RGB", (n + 1, 5)))

    monkeypatch.setattr(ingest, "fda_pages", pages)
    monkeypatch.setattr(ingest, "FigureFinder", lambda: SimpleNamespace(detect=lambda images: images,
                                                                        figures=lambda image, found: []))
    for module in (ingest, build):
        monkeypatch.setattr(module, "Embedder", FakeEmbedder)
        monkeypatch.setattr(module, "PICTURE_MODEL", Model("pictures", "x"))
    workload = [{"question_id": n, "question": str(n), "relevant_pages": [n]} for n in range(12)]

    monkeypatch.setattr(build, "Store", lambda create: Store(tmp_path / "good.db", create))
    for _ in range(2):  # the second time finds nothing left to do
        build.build(tmp_path, workload)
    assert "12 pages, 12 vectors from pictures@x" in Store(tmp_path / "good.db").summary()
    rows = [json.loads(r) for r in (tmp_path / "rankings.jsonl").read_text().splitlines()]
    assert [r["value"]["picture"][0] for r in rows] == list(range(12))

    monkeypatch.setattr(FakeEmbedder, "broken", True)
    monkeypatch.setattr(build, "Store", lambda create: Store(tmp_path / "bad.db", create))
    with pytest.raises(RuntimeError, match="too few"):
        build.build(tmp_path, workload)
