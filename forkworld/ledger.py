"""Append-only cost ledger.

Costs are estimates from requested resources and wall time. Modal bills the larger
of requested and used CPU and memory, so treat totals as a lower bound and compare
them with `modal billing summary`.
"""

import json
import threading
import time
from pathlib import Path

# $ per hour, from `modal billing rates` on 2026-11-26.
CPU_HOUR = {"sandbox": 0.1419, "function": 0.0473}  # per core
MEMORY_HOUR = {"sandbox": 0.024, "function": 0.008}  # per GiB
GPU_HOUR = {"L4": 0.80, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}


def cost(kind: str, seconds: float, cpu: float, memory_mib: int, gpu: str | None = None) -> float:
    hourly = cpu * CPU_HOUR[kind] + memory_mib / 1024 * MEMORY_HOUR[kind]
    if gpu:
        hourly += GPU_HOUR[gpu]
    return seconds / 3600 * hourly


class Ledger:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.totals: dict[str, float] = {}
        self._lock = threading.Lock()

    def record(
        self,
        kind: str,
        label: str,
        seconds: float,
        cpu: float,
        memory_mib: int,
        gpu: str | None = None,
    ) -> float:
        dollars = cost(kind, seconds, cpu, memory_mib, gpu)
        entry = dict(
            t=time.time(), kind=kind, label=label, seconds=round(seconds, 2),
            cpu=cpu, memory_mib=memory_mib, gpu=gpu, usd=round(dollars, 6),
        )  # fmt: skip
        with self._lock:
            self.totals[kind] = self.totals.get(kind, 0.0) + dollars
            with self.path.open("a") as file:
                file.write(json.dumps(entry) + "\n")
        return dollars

    @property
    def total(self) -> float:
        return sum(self.totals.values())
