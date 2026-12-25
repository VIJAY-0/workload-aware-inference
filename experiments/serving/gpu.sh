#!/usr/bin/env bash
# Everything for the GPU machine.
#   bash experiments/serving/gpu.sh setup          check the machine, install, download models (once)
#   bash experiments/serving/gpu.sh start trial    a short check of everything, in the background
#   bash experiments/serving/gpu.sh start full     the whole speed test, in the background
#   bash experiments/serving/gpu.sh start embed    image embeddings of every page, in the background
#   bash experiments/serving/gpu.sh status|logs|stop
#   bash experiments/serving/gpu.sh pack full      one file with all results, to copy back
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME="$PWD/models/hf" PYTHONUNBUFFERED=1
PY=.venv-gpu/bin/python
RUNS=data/serving/runs
PID=data/serving/run.pid

fail() { echo "STOP: $*" >&2; exit 1; }
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }

setup() {
  command -v nvidia-smi >/dev/null || fail "no NVIDIA driver"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  local driver; driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "$driver" -ge 580 ] || fail "driver $driver is too old: both engines need CUDA 13, which needs driver 580 or newer"
  docker info >/dev/null 2>&1 || fail "Docker is missing, or you can't use it. Try: sudo usermod -aG docker \$USER, then log in again"
  [ -f data/rag.db ] || fail "copy rag.db to $PWD/data/rag.db first"
  local free; free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  [ -x "$PY" ] || [ "$free" -ge 150 ] || fail "only ${free} GB free on this disk, 150 GB needed the first time"
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
  uv venv --quiet --allow-existing --python 3.12 .venv-gpu
  uv pip install --quiet --python "$PY" -r experiments/serving/requirements.txt
  "$PY" - <<'PYTHON'
import json
from huggingface_hub import snapshot_download
from experiments.serving.embed import MODEL
from experiments.serving.run import WORKLOAD
from experiments.serving.setups import COMPRESSED, STANDARD
from rag.store import Store
store = Store()
print(store.summary())
wanted = {p for q in json.loads(WORKLOAD.read_text(encoding="utf-8")) for p in q["pages"]}
assert all(store.page_picture(p) for p in wanted), "rag.db is missing pages the test needs"
for model in (STANDARD, COMPRESSED, MODEL):
    print("model ready:", snapshot_download(model.name, revision=model.revision))
PYTHON
  "$PY" -c 'from experiments.serving.setups import IMAGES; print(*IMAGES.values(), sep="\n")' | xargs -n1 docker pull
  "$PY" -c 'import torch; assert torch.cuda.is_available()' || fail "PyTorch can't see the GPU"
  docker run --rm --gpus all --entrypoint nvidia-smi "$("$PY" -c 'from experiments.serving.setups import IMAGES; print(IMAGES["vllm"])')" -L \
    || fail "Docker can't see the GPU: install the NVIDIA Container Toolkit"
  echo "Ready. Next: bash experiments/serving/gpu.sh start trial"
}

start() {
  [ $# -ge 1 ] || fail "say which: start trial, start full, or start embed"
  [ -x "$PY" ] || fail "run setup first"
  running && fail "already running (process $(cat "$PID"))"
  mkdir -p data/serving
  setsid nohup "$PY" -m experiments.serving.run "$@" >>data/serving/console.log 2>&1 </dev/null &
  echo $! >"$PID"
  sleep 3
  running || { tail -20 data/serving/console.log; fail "it stopped straight away"; }
  echo "Running in the background; you can log out. Follow it with: bash experiments/serving/gpu.sh logs"
}

case "${1:-}" in
  setup) setup ;;
  start) shift; start "$@" ;;
  status)
    if running; then echo "RUNNING (process $(cat "$PID"))"; else echo "NOT RUNNING"; fi
    tail -5 data/serving/console.log 2>/dev/null || true
    nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader ;;
  logs) tail -n 40 -F data/serving/console.log ;;
  stop)
    running || fail "nothing is running"
    kill "$(cat "$PID")"; echo "Stopping the server and saving..."
    for _ in $(seq 60); do running || { echo "Stopped. Start again with the same name to continue."; exit 0; }; sleep 1; done
    fail "still running after 60 s" ;;
  pack)
    [ -d "$RUNS/${2:?say which run, such as: pack full}" ] || fail "no run called $2"
    tar -czf "results-$2.tar.gz" -C "$RUNS" "$2"; ls -lh "results-$2.tar.gz" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
