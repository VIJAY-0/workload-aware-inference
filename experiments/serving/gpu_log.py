"""Log the GPU, CPU and memory every 100 ms, as its own process so it can't slow the simulated users.

The GPU itself refreshes some readings, such as how busy it is, less often than that; those repeat.
Run: python -m experiments.serving.gpu_log out.csv
"""

from __future__ import annotations

import csv
import signal
import sys
import time

import psutil
import pynvml as nv

EVERY = 0.1  # seconds
COLUMNS = ("time", "gpu_busy_percent", "gpu_memory_busy_percent", "gpu_memory_mb", "power_watts", "temperature_c",
           "gpu_clock_mhz", "memory_clock_mhz", "slowdown_reasons", "cpu_percent", "ram_mb")


def reading(gpu) -> list:
    busy = nv.nvmlDeviceGetUtilizationRates(gpu)
    return [round(time.time(), 3), busy.gpu, busy.memory, nv.nvmlDeviceGetMemoryInfo(gpu).used // 2**20,
            round(nv.nvmlDeviceGetPowerUsage(gpu) / 1000, 1),
            nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
            nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
            nv.nvmlDeviceGetCurrentClocksThrottleReasons(gpu), psutil.cpu_percent(),
            psutil.virtual_memory().used // 2**20]


def main(path: str) -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    with open(path, "a", newline="", buffering=1) as file:
        out = csv.writer(file)
        if file.tell() == 0:
            out.writerow(COLUMNS)
        due = time.monotonic()
        while True:
            out.writerow(reading(gpu))
            due = max(due + EVERY, time.monotonic())  # a late reading doesn't cause a burst of them
            time.sleep(max(0.0, due - time.monotonic()))


if __name__ == "__main__":
    main(sys.argv[1])
