"""Workload and node pool from the Alibaba GPU trace (cluster-trace-gpu-v2023,
the 'openb' trace used in the FGD scheduling paper, USENIX ATC '23).

See docs/design.md for details.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
REGIONS = ["us-east", "us-west", "eu-west", "eu-central", "ap-south", "ap-east"]
# Relative inference throughput vs. the trace reference (G2 = 1.0).
SPEED = {"G2": 1.0, "G3": 1.2, "T4": 0.8, "P100": 0.9, "V100M16": 1.4, "V100M32": 1.5, "A10": 1.3}
MAX_RUNTIME = 86_400


def rtt_matrix(seed: int = 3) -> list[list[float]]:
    """Round-trip times in seconds between regions (5 ms in-region, 40-220 ms across)."""
    rng = random.Random(seed)
    n = len(REGIONS)
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = 0.005 if i == j else rng.uniform(0.04, 0.22)
            m[i][j] = m[j][i] = v
    return m


def load_nodes(n: int = 150, seed: int = 11) -> list[dict]:
    rows = list(csv.DictReader(open(DATA / "openb_node_list_gpu_node.csv", encoding="utf-8", newline="")))
    rng = random.Random(seed)
    sample = rng.sample(rows, n)
    return [{"idx": i, "name": r["sn"], "model": r["model"], "gpus": int(r["gpu"]),
             "speed": SPEED[r["model"]], "region": rng.randrange(len(REGIONS))}
            for i, r in enumerate(sample)]


def load_jobs(nodes: list[dict], target_load: float = 0.85, seed: int = 5, skip_sparse_prefix: int = 25) -> tuple[list[dict], float]:
    rows = [r for r in csv.DictReader(open(DATA / "openb_pod_list_default.csv", encoding="utf-8", newline="")) if int(r["num_gpu"]) > 0]
    rng = random.Random(seed)
    jobs = []
    for i, r in enumerate(sorted(rows, key=lambda r: int(r["creation_time"]))):
        start = int(r["scheduled_time"] or r["creation_time"])
        dur = min(max(int(r["deletion_time"]) - start, 30), MAX_RUNTIME)
        jobs.append({"id": i, "name": r["name"], "t_trace": int(r["creation_time"]),
                     "num_gpu": int(r["num_gpu"]), "milli": int(r["gpu_milli"]),
                     "runtime_ref": float(dur), "qos": r["qos"], "client": rng.randrange(48),
                     "region": rng.randrange(len(REGIONS))})
    # The trace has ~20 scattered pods over its first ~100 days, then dense
    # arrivals. Replay from the start of the dense period.
    jobs = jobs[skip_sparse_prefix:]
    for i, j in enumerate(jobs):
        j["id"] = i
    demand = sum(j["runtime_ref"] * j["num_gpu"] * j["milli"] / 1000 for j in jobs)
    capacity = sum(n["gpus"] * n["speed"] for n in nodes)
    span = jobs[-1]["t_trace"] - jobs[0]["t_trace"]
    compression = span * target_load * capacity / demand
    t0 = jobs[0]["t_trace"]
    for j in jobs:
        j["arrival"] = (j["t_trace"] - t0) / compression
    return jobs, compression
