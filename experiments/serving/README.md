# On the GPU: build the database, then the speed test

Simulated users ask our 364 real questions, each with its 3 page pictures, to one GPU running Qwen3-VL-8B. Nine setups are compared; they are listed in `setups.py`. Before that, the same machine builds `rag.db` from nothing: it downloads the documents, finds the figures and makes the text and image embeddings.

**Time and cost (estimates):** setup 45 min, build about 1 hour (never timed yet), trial 15 min, full speed test up to 3 hours. About 5 hours, or $11.

## The machine

- AWS `g6e.2xlarge` (one L40S 48 GB, 8 vCPUs) with a 250 GB EBS disk (150 GB must be free)
- An Ubuntu image with an NVIDIA driver 580 or newer, Docker and the NVIDIA Container Toolkit. AWS's "Deep Learning Base" GPU images are made for this; `setup` checks all of it.

## Run it

```
# On the GPU machine
git clone <your repo> rag && cd rag
bash experiments/serving/gpu.sh setup         # check, install, download the answer models (once)
bash experiments/serving/gpu.sh start build   # download the documents, prepare them, make the embeddings
bash experiments/serving/gpu.sh logs          # watch it; Ctrl+C only stops watching
bash experiments/serving/gpu.sh start trial   # when the build is done: both engines, briefly
bash experiments/serving/gpu.sh start full    # the speed test; you can log out
bash experiments/serving/gpu.sh status
bash experiments/serving/gpu.sh pack build    # makes results-build.tar.gz
bash experiments/serving/gpu.sh pack full     # makes results-full.tar.gz

# On your PC
scp "<host>:rag/results-*.tar.gz" .
scp <host>:rag/data/rag.db data/rag-new.db    # up to 2.9 GB; keep the old one until this is checked
```

**Other embedding models:** put your choice in front of `start build`. The names are in `rag/config.py`.

```
RAG_PICTURE_MODEL=tomoro-8b bash experiments/serving/gpu.sh start build
```

If there is already a `data/rag.db`, the build only adds what is missing. One start at a time: wait for "Finished" before the next.

Start the full test only if the trial's last line says "Everything worked".

`stop` ends a run cleanly, and the same `start` command continues where it stopped. If one setup fails, the rest still run; `start full` again retries only what is missing.

**Afterwards, stop the machine.** The scripts never do that for you.

## What is saved

Everything is in `data/serving/runs/<build, trial or full>/`:

| File | Contents |
|---|---|
| `run.log` | What happened, one line per step |
| `environment_*.json` | GPU, driver, CPU, engine versions, code version, every command |
| `report.md`, `summary.csv` | Results of every setup, updated as each one ends |
| `<setup>/gpu.csv` | Every 100 ms: GPU busy, memory, power, temperature, clocks, slowdowns, CPU, RAM |
| `<setup>/server.log` | Everything the engine printed |
| `<setup>/server_metrics.jsonl` | Every second: the engine's own numbers, such as questions running and waiting, and memory used |
| `<setup>/answers.jsonl` | All 364 answers, to compare quality |
| `<setup>/users_016/requests.jsonl` | Every question: first word, time per word piece, longest pause, tokens, tokens reused, errors |
| `<setup>/users_016/summary.json` | Medians and the slowest 5% and 1% for that number of users |
| `gpu.csv` (build) | The same 100 ms readings during the build |
| `rankings.jsonl` (build) | The 50 best pages by image for each question, ready for step B |

`data/serving/console.log` has the output of all runs together. All times are in the same clock, so the files can be lined up.

## How it is measured

- A simulated user asks, waits for the whole answer, and at once asks the next question. Real people pause to read, so one simulated user stands for several.
- Users arrive over 10 s, then 60 s are counted. The engine forgets all pages before each step.
- **Fast enough** means that for 95% of questions the first word comes within 2 s and later word pieces within 50 ms each, with no errors. After two slow steps in a row, larger numbers are skipped.
- Every setup gets the same questions in the same order for each user.
- The image embeddings are checked by searching with them. The last lines of the build's `run.log` say how often a correct page is in the first 3; under half counts as a failure.
