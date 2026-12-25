# On the GPU: the speed test, then the image embeddings

Simulated users ask our 364 real questions, each with its 3 page pictures, to one GPU running Qwen3-VL-8B. Nine setups are compared; they are listed in `setups.py`. Afterwards, the same machine makes the image embeddings of all 2,313 pages with `tomoro-colqwen3-embed-4b` and saves them in `rag.db`.

**Time and cost (estimates):** setup 45 min, trial 20 min, full speed test up to 3 hours, image embeddings 30 to 60 min. About 5 hours, or $11.

## The machine

- AWS `g6e.2xlarge` (one L40S 48 GB, 8 vCPUs) with a 250 GB EBS disk (150 GB must be free)
- An Ubuntu image with an NVIDIA driver 580 or newer, Docker and the NVIDIA Container Toolkit. AWS's "Deep Learning Base" GPU images are made for this; `setup` checks all of it.

## Run it

```
# On the GPU machine
git clone <your repo> rag && cd rag && mkdir -p data

# On your PC: copy the database (992 MB)
scp data/rag.db <host>:rag/data/

# On the GPU machine
bash experiments/serving/gpu.sh setup         # check, install, download (once)
bash experiments/serving/gpu.sh start trial   # both engines and 8 image embeddings, briefly
bash experiments/serving/gpu.sh logs          # watch it; Ctrl+C only stops watching
bash experiments/serving/gpu.sh start full    # the speed test; you can log out
bash experiments/serving/gpu.sh start embed   # after it: the image embeddings
bash experiments/serving/gpu.sh status
bash experiments/serving/gpu.sh pack full     # makes results-full.tar.gz
bash experiments/serving/gpu.sh pack embed    # makes results-embed.tar.gz

# On your PC
scp "<host>:rag/results-*.tar.gz" .
scp <host>:rag/data/rag.db data/rag-new.db      # up to 2.9 GB; keep the old one until this is checked
```

Start the full test only if the trial's last line says "Everything worked".

`stop` ends a run cleanly, and the same `start` command continues where it stopped. If one setup fails, the rest still run; `start full` again retries only what is missing.

**Afterwards, stop the machine.** The scripts never do that for you.

## What is saved

Everything is in `data/serving/runs/<trial, full or embed>/`:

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
| `image-embeddings/gpu.csv` | The same 100 ms readings while the image embeddings are made |
| `image-embeddings/rankings.jsonl` | The 50 best pages by image for each question, ready for step B |

`data/serving/console.log` has the output of all runs together. All times are in the same clock, so the files can be lined up.

## How it is measured

- A simulated user asks, waits for the whole answer, and at once asks the next question. Real people pause to read, so one simulated user stands for several.
- Users arrive over 10 s, then 60 s are counted. The engine forgets all pages before each step.
- **Fast enough** means that for 95% of questions the first word comes within 2 s and later word pieces within 50 ms each, with no errors. After two slow steps in a row, larger numbers are skipped.
- Every setup gets the same questions in the same order for each user.
- The image embeddings are checked by searching with them. The trial must put the right page first, out of 8, for at least half the questions. The last lines of `run.log` say how often a correct page is in the first 3.
