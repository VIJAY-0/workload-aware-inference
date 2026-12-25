"""Run every setup: start its server, raise the number of users step by step, save everything, go on to the next.

Finished parts are skipped, so an interrupted run continues where it stopped. Normally started by gpu.sh.
Run: python -m experiments.serving.run full
     python -m experiments.serving.run build     (make rag.db: download, prepare, embed)
     python -m experiments.serving.run trial     (a few minutes, to check that both engines work)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import aiohttp

from rag.answer import request_body
from rag.config import DATA, ROOT
from rag.store import Store

from . import report
from .build import build
from .load import RAMP, connect, each_once, level, summarise
from .setups import IMAGES, PORT, SETUPS, USERS, Setup

URL = f"http://127.0.0.1:{PORT}"
CONTAINER = "rag-server"
START_LIMIT = 1200  # seconds a server may take to load
WORKLOAD = Path(__file__).with_name("workload.json")
log = logging.getLogger("run")


def save(path: Path, value) -> None:
    """Written completely or not at all, because its presence means this part is finished."""
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)


def save_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as problem:
        return f"unavailable: {problem}"


def environment() -> dict:
    return {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "commit": output("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "uncommitted": output("git", "-C", str(ROOT), "status", "--short"),
            "gpu": output("nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit", "--format=csv,noheader"),
            "cpu": output("lscpu"), "memory": output("free", "-h"), "system": output("uname", "-a"),
            "images": {e: output("docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", i)
                       for e, i in IMAGES.items()},
            "setups": [{**asdict(s), "command": s.server()} for s in SETUPS]}


def make_bodies(store: Store, workload: list[dict], setup: Setup) -> dict[int, bytes]:
    """Every request ready to send, so preparing pictures takes no time during the measurement."""
    out = {}
    for q in workload:
        pages = sorted(q["pages"]) if setup.same_order else q["pages"]
        body = request_body(q["question"], store.pages(pages), store.page_picture, setup.side)
        body |= {"model": "rag", "stream": True, "stream_options": {"include_usage": True}}
        out[q["question_id"]] = json.dumps(body).encode()
    return out


@contextmanager
def server(setup: Setup, folder: Path) -> Iterator[None]:
    """The engine's container, with its output in server.log."""
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    cache = DATA / "serving" / "cache" / setup.engine  # compiled code, so later starts are faster
    cache.mkdir(parents=True, exist_ok=True)
    command, *arguments = setup.server()
    subprocess.run(["docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "--ipc", "host", "--network", "host",
                    "-v", f"{Path(os.environ['HF_HOME']).resolve()}:/models", "-v", f"{cache.resolve()}:/root/.cache",
                    "-e", "HF_HOME=/models", "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_SERVER_DEV_MODE=1",
                    "--entrypoint", command, IMAGES[setup.engine], *arguments], check=True, capture_output=True)
    with (folder / "server.log").open("ab") as file:
        copier = subprocess.Popen(["docker", "logs", "-f", CONTAINER], stdout=file, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            subprocess.run(["docker", "stop", "-t", "20", CONTAINER], capture_output=True)
            copier.wait(timeout=30)
            subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)


@contextmanager
def gpu_log(folder: Path) -> Iterator[None]:
    with (folder / "gpu_log.err").open("ab") as errors:
        logger = subprocess.Popen([sys.executable, "-m", f"{__package__}.gpu_log", str(folder / "gpu.csv")],
                                  cwd=ROOT, stderr=errors)
        try:
            yield
            if logger.poll() is not None:
                raise RuntimeError(f"GPU logging stopped early: see {folder / 'gpu_log.err'}")
        finally:
            logger.terminate()
            logger.wait()


async def wait_until_ready(bodies: dict[int, bytes]) -> None:
    started = time.time()
    async with connect() as session:
        while True:
            try:
                async with session.get(f"{URL}/health") as response:
                    if response.status == 200:
                        break
            except aiohttp.ClientError:
                pass
            if output("docker", "inspect", "-f", "{{.State.Running}}", CONTAINER) != "true":
                raise RuntimeError("The server stopped while starting")
            if time.time() - started > START_LIMIT:
                raise RuntimeError(f"The server was not ready after {START_LIMIT} s")
            await asyncio.sleep(2)
    first = (await each_once(URL, dict(list(bodies.items())[:1]), 1))[0]
    if first["error"]:
        raise RuntimeError(f"The first question failed: {first['error']}")
    log.info("  ready after %.0f s", time.time() - started)


async def forget(engine: str) -> None:
    """Empty the server's memory of pages it has read, so every step starts equal."""
    paths = ("/flush_cache",) if engine == "sglang" else ("/reset_prefix_cache", "/reset_mm_cache", "/reset_encoder_cache")
    async with connect() as session:
        for path in paths:
            for attempt in range(10):
                async with session.post(URL + path) as response:
                    if response.status == 200:
                        break
                await asyncio.sleep(1)  # it refuses while the last answers are still being cleaned up
            else:
                raise RuntimeError(f"{path} was refused: HTTP {response.status}")


def parse_metrics(text: str) -> dict[str, float]:
    """The server's own numbers, summed over labels, without the bulky histogram buckets."""
    out: dict[str, float] = {}
    for name, value in re.findall(r"^((?:vllm|sglang):\w+)(?:\{.*\})? (\S+)", text, re.M):
        if not name.endswith(("_bucket", "_created", "_info")):
            out[name] = out.get(name, 0.0) + float(value)
    return out


async def watch_server(path: Path) -> None:
    """The server's own numbers, every second."""
    async with connect() as session:
        with path.open("a", buffering=1) as file:
            while True:
                try:
                    async with session.get(f"{URL}/metrics") as response:
                        file.write(json.dumps({"time": round(time.time(), 3), **parse_metrics(await response.text())}) + "\n")
                except aiohttp.ClientError as problem:
                    log.warning("  server numbers not read: %s", problem)
                await asyncio.sleep(1)


def machine_use(path: Path, start: float, end: float) -> dict:
    with path.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["ram_mb"] and start <= float(r["time"]) < end]
    if not rows:
        raise RuntimeError("No GPU readings for this step")
    numbers = lambda name: [float(r[name]) for r in rows]  # noqa: E731
    mean = lambda name: round(sum(numbers(name)) / len(rows), 1)  # noqa: E731
    return {"gpu_readings": len(rows), "gpu_busy_percent": mean("gpu_busy_percent"), "power_watts": mean("power_watts"),
            "gpu_memory_mb": max(numbers("gpu_memory_mb")), "cpu_percent": mean("cpu_percent")}


async def measure(setup: Setup, folder: Path, bodies: dict[int, bytes], users: tuple[int, ...], seconds: float) -> None:
    await wait_until_ready(bodies)
    watcher = asyncio.create_task(watch_server(folder / "server_metrics.jsonl"))
    try:
        if not (folder / "answers.jsonl").exists():
            rows = await each_once(URL, bodies, 16)
            save_rows(folder / "answers.jsonl", rows)
            log.info("  answered all %d questions once, %d errors", len(rows), sum(bool(r["error"]) for r in rows))
        too_slow = 0
        for count in users:
            step = folder / f"users_{count:03}"
            if not (step / "summary.json").exists():
                step.mkdir(exist_ok=True)
                await forget(setup.engine)
                start = time.time() + RAMP
                rows = await level(URL, bodies, count, seconds)
                save_rows(step / "requests.jsonl", rows)
                save(step / "summary.json", {"users": count, "start": start, "seconds": seconds,
                                             **summarise(rows, start, seconds),
                                             **machine_use(folder / "gpu.csv", start, start + seconds)})
            result = json.loads((step / "summary.json").read_text(encoding="utf-8"))
            ok = report.fast_enough(result)
            log.info("  %3d users: %s", count, report.line(result))
            too_slow = 0 if ok else too_slow + 1
            if too_slow == 2:
                log.info("  too slow twice in a row, so larger numbers of users are skipped")
                break
    finally:
        watcher.cancel()


def run(name: str, setups: list[Setup], users: tuple[int, ...], seconds: float, workload: list[dict]) -> list[str]:
    """Returns the names of the setups that failed."""
    folder = DATA / "serving" / "runs" / name
    store, failed = Store(), []
    for number, setup in enumerate(setups, 1):
        here = folder / setup.name
        if (here / "done").exists():
            log.info("[%d/%d] %s: already done", number, len(setups), setup.name)
            continue
        here.mkdir(exist_ok=True)
        log.info("[%d/%d] %s: %s", number, len(setups), setup.name, setup.changes)
        settings, path = json.loads(json.dumps({**asdict(setup), "command": setup.server()})), here / "setup.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{setup.name} was changed since this run began. Use a new run name.")
        save(path, settings)
        try:
            bodies = make_bodies(store, workload, setup)
            with gpu_log(here), server(setup, here):
                asyncio.run(measure(setup, here, bodies, users, seconds))
            (here / "done").touch()
        except Exception:  # one broken setup must not waste the rest of the paid time
            log.exception("  %s failed; see %s. Going on to the next.", setup.name, here / "server.log")
            failed.append(setup.name)
        report.write(folder)
    return failed


def run_build(folder: Path, workload: list[dict]) -> list[str]:
    try:
        with gpu_log(folder):
            build(folder, workload)
    except Exception:
        log.exception("The build failed. Start it again to continue where it stopped")
        return ["build"]
    return []


def check_database(workload: list[dict]) -> None:
    pictures = Store().page_picture
    if not all(pictures(p) for q in workload for p in q["pages"]):
        raise SystemExit("rag.db is missing pages. Finish it first: gpu.sh start build")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("build", "trial", "full"))
    parser.add_argument("--name", help="folder for the results; the same name continues an earlier run")
    parser.add_argument("--only", nargs="+", choices=[s.name for s in SETUPS], help="run only these setups")
    parser.add_argument("--seconds", type=float, default=60, help="counted time for each number of users")
    args = parser.parse_args()
    name = args.name or args.kind
    if not re.fullmatch(r"[\w-]+", name):
        parser.error("The name can only have letters, numbers, - and _")
    folder = DATA / "serving" / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(folder / "run.log", encoding="utf-8"), logging.StreamHandler()])
    for ours in ("run", "rag"):  # other libraries only report problems
        logging.getLogger(ours).setLevel(logging.INFO)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Stopped"))  # lets the server shut down properly
    save(folder / f"environment_{time.strftime('%Y%m%d_%H%M%S')}.json", environment())
    workload = json.loads(WORKLOAD.read_text(encoding="utf-8"))
    setups = [s for s in SETUPS if not args.only or s.name in args.only]
    if args.kind != "build":
        check_database(workload)
    if args.kind == "trial":  # both engines, briefly
        setups = [s for s in setups if args.only or s.name in ("0-default", "5-sglang")]
        failed = run(name, setups, (1, 4), 10, workload[:12])
    elif args.kind == "build":
        failed = run_build(folder, workload)
    else:
        failed = run(name, setups, USERS, args.seconds, workload)
    log.info("Finished. %s Results: %s", f"Failed: {', '.join(failed)}." if failed else "Everything worked.", folder)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
