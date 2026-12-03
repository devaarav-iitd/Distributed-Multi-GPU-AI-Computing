"""Benchmark baseline vs central-reference vs protocol on the Alibaba trace.

See docs/design.md for details.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpunet import crypto  # noqa: E402
from gpunet.sim import Config, Sim  # noqa: E402
from gpunet.trace import load_jobs, load_nodes  # noqa: E402

POLICIES = ["baseline", "central", "protocol"]


def flat(m):
    return {"util": m["gpu_utilization"], "alloc_mean": m["allocation_latency_s"]["mean"],
            "alloc_p50": m["allocation_latency_s"]["p50"], "alloc_p95": m["allocation_latency_s"]["p95"],
            "negotiation_ms": m["negotiation_latency_ms"]["mean"], "thr_jobs_h": m["throughput_jobs_per_h"],
            "jct_h": m["jct_mean_h"], "jobs_killed": m["recovery"]["jobs_killed"],
            "recovery_s": m["recovery"]["mean_recovery_s"],
            "wrong_accepted": m["security"]["wrong_results_accepted"],
            "fraud_detected": m["security"]["fraud_detected"],
            "usd_per_correct_gpu_h": m["cost"]["usd_per_correct_gpu_h"],
            "wasted_gpu_h": m["cost"]["wasted_gpu_h"],
            "verify_overhead_pct": m["cost"]["verification_overhead_pct"]}


def main(a):
    nodes = load_nodes(a.nodes)
    out = {"config": vars(a), "runs": []}
    for load in a.loads:
        jobs, comp = load_jobs(nodes, target_load=load)
        for seed in (a.seeds if load == a.loads[0] else a.seeds[:1]):
            for p in POLICIES:
                for k in crypto.OPS:
                    crypto.OPS[k] = 0
                t0 = time.time()
                m = Sim(nodes, jobs, Config(policy=p, seed=seed)).run().metrics()
                m.update(load=load, seed=seed, compression=comp, wall_s=round(time.time() - t0, 1))
                out["runs"].append(m)
                print(f"load={load} seed={seed} {p:9s} util={m['gpu_utilization']:.3f} "
                      f"alloc_mean={m['allocation_latency_s']['mean']:.1f}s "
                      f"thr={m['throughput_jobs_per_h']:.0f}/h ({m['wall_s']}s)", flush=True)

    summ = {}
    for load in a.loads:
        summ[str(load)] = {}
        for p in POLICIES:
            rs = [flat(r) for r in out["runs"] if r["load"] == load and r["policy"] == p]
            summ[str(load)][p] = {k: (round(st.mean(x[k] for x in rs), 4) if all(x[k] is not None for x in rs) else None)
                                  for k in rs[0]}
            summ[str(load)][p]["n_seeds"] = len(rs)
        b, pr = summ[str(load)]["baseline"], summ[str(load)]["protocol"]
        summ[str(load)]["protocol_vs_baseline"] = {
            "alloc_latency_mean_reduction_pct": round(100 * (1 - pr["alloc_mean"] / b["alloc_mean"]), 1),
            "alloc_latency_p95_reduction_pct": round(100 * (1 - pr["alloc_p95"] / b["alloc_p95"]), 1),
            "negotiation_latency_reduction_pct": round(100 * (1 - pr["negotiation_ms"] / b["negotiation_ms"]), 1),
            "utilization_change_pct": round(100 * (pr["util"] / b["util"] - 1), 1),
            "utilization_change_pp": round(100 * (pr["util"] - b["util"]), 1),
            "throughput_change_pct": round(100 * (pr["thr_jobs_h"] / b["thr_jobs_h"] - 1), 1),
            "jct_reduction_pct": round(100 * (1 - pr["jct_h"] / b["jct_h"]), 1),
            "recovery_time_reduction_pct": round(100 * (1 - pr["recovery_s"] / b["recovery_s"]), 1)
            if pr["recovery_s"] and b["recovery_s"] else None,
        }
    out["summary"] = summ
    proto = [r for r in out["runs"] if r["policy"] == "protocol"]
    out["protocol_security"] = [{"load": r["load"], "seed": r["seed"], **r["security"], "ledger": r.get("ledger"),
                                 "crypto_ops": r["crypto_ops"]} for r in proto]
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "benchmark.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print(json.dumps(out["protocol_security"], indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=150)
    ap.add_argument("--loads", type=float, nargs="+", default=[2.5, 5.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main(ap.parse_args())
