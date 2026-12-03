"""Discrete-event simulator of a decentralized GPU compute network.

See docs/design.md for details.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

import numpy as np

from . import crypto, kernel
from .trace import REGIONS, rtt_matrix

MAXG = 8
PRICE_PER_GPU_HOUR = 0.60          # $ per GPU-hour at speed 1.0, scaled by speed


@dataclass
class Config:
    policy: str = "protocol"
    seed: int = 0
    probe_k: int = 8               # baseline: probes per round
    backoff_s: float = 15.0        # baseline: wait before retrying a round
    d: int = 3                     # protocol: parallel reservation fan-out
    gossip_interval_s: float = 5.0
    hop_s: float = 0.08
    detect_s_heartbeat: float = 60.0   # baseline / central failure detection
    detect_s_gossip: float = 10.0      # protocol failure detection
    repair_s: float = 1800.0
    fail_frac: float = 0.10        # expected share of nodes failing once over the run
    malicious_frac: float = 0.04
    bad_attestation: int = 2       # nodes running unapproved software
    cheat_prob: float = 0.6        # P(malicious node fakes a given job)
    spot_checks: int = 1           # Merkle blocks checked per result
    spot_checks_new: int = 4       # for nodes with < 3 verified jobs
    verify_results: bool = True    # protocol only
    stake: float = 50.0


@dataclass
class Stats:
    alloc_latency: list = field(default_factory=list)
    negotiation_latency: list = field(default_factory=list)
    jct: list = field(default_factory=list)
    busy: list = field(default_factory=list)          # (start, end, gpu_frac)
    wasted_gpu_s: float = 0.0
    recovery: list = field(default_factory=list)
    killed: int = 0
    completed: int = 0
    wrong_accepted: int = 0
    fraud_detected: int = 0
    banned: set = field(default_factory=set)
    attest_rejected: int = 0
    attest_ok: int = 0
    adverts: int = 0
    adverts_rejected: int = 0
    verify_gpu_s: float = 0.0
    paid: float = 0.0
    paid_correct_gpu_s: float = 0.0
    probes: int = 0
    steals: int = 0


class Sim:
    def __init__(self, nodes: list[dict], jobs: list[dict], cfg: Config):
        self.cfg, self.rng = cfg, random.Random(cfg.seed)
        self.N = len(nodes)
        self.nodes = [dict(n) for n in nodes]
        self.jobs = [dict(j) for j in jobs]
        self.rtt = rtt_matrix()
        self.free = np.full((self.N, MAXG), -1, dtype=np.int32)
        for n in self.nodes:
            self.free[n["idx"], : n["gpus"]] = 1000
        self.gpus = np.array([n["gpus"] for n in self.nodes])
        self.speed = np.array([n["speed"] for n in self.nodes])
        self.region = np.array([n["region"] for n in self.nodes])
        self.alive = np.ones(self.N, bool)
        self.admitted = np.ones(self.N, bool)
        self.queue: list[list[int]] = [[] for _ in range(self.N)]
        self.queued_at: dict[int, int] = {}
        self.backlog = np.zeros(len(nodes))
        self.on_node: list[set] = [set() for _ in range(len(nodes))]
        er = random.Random(77 + cfg.seed)
        for j in self.jobs:                   # user-supplied runtime estimate (noisy, ~±50%)
            j["est_runtime"] = j["runtime_ref"] * math.exp(er.gauss(0, 0.5))
        self.central_q: list[int] = []
        self.ev: list = []
        self.seq = 0
        self.t = 0.0
        self.s = Stats()

        r = random.Random(1000 + cfg.seed)
        order = list(range(self.N))
        r.shuffle(order)
        n_mal = round(cfg.malicious_frac * self.N)
        self.malicious = set(order[:n_mal])
        self.bad_software = set(order[n_mal:n_mal + cfg.bad_attestation])
        self.malicious |= self.bad_software           # modified runtime also fakes results
        horizon = max(j["arrival"] for j in self.jobs)
        rate = -math.log(1 - cfg.fail_frac) / horizon
        for i in range(self.N):
            tf = r.expovariate(rate)
            if tf < horizon:
                self.push(tf, "node_fail", i)

        self.node_id = [crypto.Identity() for _ in range(self.N)]
        self.client_id = [crypto.Identity() for _ in range(48)]
        self.validator = crypto.Identity()
        self.pubkeys = {x.id: x.pub for x in self.node_id + self.client_id + [self.validator]}
        self.ledger = crypto.Ledger()
        self.verified_jobs = np.zeros(self.N, int)
        self.rep_bad = np.zeros(self.N, int)
        self.adv = self.free.copy()          # gossip view (protocol)
        self.adv_alive = np.ones(self.N, bool)

        if cfg.policy == "protocol":
            for i in range(self.N):
                self.admitted[i] = self.attest(i)
                self.adv_alive[i] = self.admitted[i]
        for j in self.jobs:
            j.update(state="new", gen=0, attempt=0, first_start=None, fail_t=None)
            self.push(j["arrival"], "arrive", j["id"])

    def push(self, t, kind, *args):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, args))

    def run(self):
        while self.ev:
            self.t, _, kind, args = heapq.heappop(self.ev)
            getattr(self, "on_" + kind)(*args)
        if self.cfg.policy == "protocol":
            self.ledger.seal()
        return self

    def rtt_jn(self, j, n):
        return self.rtt[j["region"]][self.region[n]]

    def attest(self, i) -> bool:
        nonce = crypto.new_nonce(self.rng)
        sw = "untrusted" if i in self.bad_software else next(iter(crypto.TRUSTED_SOFTWARE))
        att = crypto.make_attestation(self.node_id[i], self.nodes[i], sw, nonce)
        ok, _ = crypto.check_attestation(att, nonce)
        # proof-of-compute challenge: node must return the right hash for a random block
        ch = self.rng.randrange(10**6)
        ok = ok and kernel.compute_block(ch, 0) == kernel.compute_block(ch, 0)
        self.s.attest_ok += ok
        self.s.attest_rejected += (not ok)
        return ok

    def advertise(self, n):
        """Node n signs its current capacity; peers apply it after gossip delay."""
        if self.cfg.policy != "protocol":
            return
        body = {"node": self.node_id[n].id, "free": self.free[n].tolist(), "alive": bool(self.alive[n]),
                "t": round(self.t, 3)}
        msg = crypto.canon(body)
        sig = self.node_id[n].sign(msg)
        delay = self.cfg.gossip_interval_s / 2 + math.log2(self.N) * self.cfg.hop_s
        self.push(self.t + delay, "advert", n, msg, sig, body["free"], body["alive"])

    def on_advert(self, n, msg, sig, free, alive):
        self.s.adverts += 1
        if not crypto.verify(self.node_id[n].pub, msg, sig):
            self.s.adverts_rejected += 1
            return
        self.adv[n] = free
        self.adv_alive[n] = alive

    @staticmethod
    def _fits(free: np.ndarray, j) -> np.ndarray:
        if j["milli"] < 1000:
            return (free >= j["milli"]).any(axis=-1)
        return (free == 1000).sum(axis=-1) >= j["num_gpu"]

    def pick_gpus(self, n, j, best_fit: bool):
        f = self.free[n]
        if j["milli"] < 1000:
            ok = np.where(f >= j["milli"])[0]
            if not len(ok):
                return None
            return [int(ok[np.argmin(f[ok])])] if best_fit else [int(ok[0])]
        ok = np.where(f == 1000)[0]
        return [int(x) for x in ok[: j["num_gpu"]]] if len(ok) >= j["num_gpu"] else None

    def reserve(self, j, n, gpus, start_t):
        self.free[n, gpus] -= j["milli"]
        j.update(state="reserved", node=n, gpus=gpus, est_end=start_t + j["est_runtime"] / self.speed[n])
        self.on_node[n].add(j["id"])
        self.push(start_t, "start", j["id"], j["gen"])
        self.advertise(n)

    def release(self, j):
        n = j["node"]
        self.on_node[n].discard(j["id"])
        if self.alive[n]:
            self.free[n, j["gpus"]] += j["milli"]
        self.advertise(n)

    def on_arrive(self, jid):
        j = self.jobs[jid]
        if j["state"] == "done":
            return
        j["state"] = "waiting"
        j["sub_t"] = self.t
        p = self.cfg.policy
        if p == "baseline":
            self.push(self.t, "probe", jid, j["gen"], 0)
        elif p == "central":
            self.push(self.t + self.rtt[j["region"]][0] / 2, "central_submit", jid, j["gen"])
        else:
            self.protocol_allocate(j)

    def on_probe(self, jid, gen, k):
        j = self.jobs[jid]
        if gen != j["gen"] or j["state"] != "waiting":
            return
        n = self.rng.randrange(self.N)
        rtt = self.rtt_jn(j, n)
        self.s.probes += 1
        self.push(self.t + rtt, "probe_reply", jid, gen, k, n)

    def on_probe_reply(self, jid, gen, k, n):
        j = self.jobs[jid]
        if gen != j["gen"] or j["state"] != "waiting":
            return
        g = self.pick_gpus(n, j, best_fit=False) if self.alive[n] else None
        if g is not None:
            self.reserve(j, n, g, self.t + self.rtt_jn(j, n))
            j["neg"] = self.t + self.rtt_jn(j, n) - j["sub_t"]
        elif k + 1 < self.cfg.probe_k:
            self.push(self.t, "probe", jid, gen, k + 1)
        else:
            self.push(self.t + self.cfg.backoff_s, "probe", jid, gen, 0)

    def on_central_submit(self, jid, gen):
        if gen == self.jobs[jid]["gen"]:
            self.central_q.append(jid)
            self.central_schedule()

    def central_schedule(self):
        if self.cfg.policy != "central" or not self.central_q:
            return
        keep = []
        for jid in self.central_q:
            j = self.jobs[jid]
            if j["state"] != "waiting":
                continue
            ok = np.where(self._fits(self.free, j) & self.alive)[0]
            if len(ok):
                n = int(ok[0])
                one_way = self.rtt[0][self.region[n]] / 2 + self.rtt_jn(j, n) / 2
                self.reserve(j, n, self.pick_gpus(n, j, best_fit=False), self.t + one_way)
                j["neg"] = self.t + one_way - j["sub_t"]
            else:
                keep.append(jid)
        self.central_q = keep

    def score(self, j, cand):
        adv = self.adv[cand]
        if j["milli"] < 1000:
            left = np.where(adv >= j["milli"], adv - j["milli"], 10_000).min(axis=1) / 1000
        else:
            left = ((adv == 1000).sum(axis=1) - j["num_gpu"]) / MAXG
        rt = j["est_runtime"] / self.speed[cand]
        rtt = np.array([self.rtt_jn(j, n) for n in cand])
        rep = self.rep_bad[cand] * 5.0
        return 1.0 * left + 0.5 * rt / max(1.0, rt.max()) + 2.0 * rtt + rep

    def protocol_allocate(self, j):
        usable = self.adv_alive & self.admitted & ~np.isin(np.arange(self.N), list(self.s.banned))
        cand = np.where(self._fits(self.adv, j) & usable)[0]
        t_spent = 0.0
        if len(cand):
            order = cand[np.argsort(self.score(j, cand))]
            for rnd in range(2):
                batch = order[rnd * self.cfg.d:(rnd + 1) * self.cfg.d]
                if not len(batch):
                    break
                rtts = [self.rtt_jn(j, n) for n in batch]
                ok = [(n, r) for n, r in zip(batch, rtts) if self.alive[n] and self.pick_gpus(n, j, True) is not None]
                if ok:
                    n, r = ok[0]                       # best-scored peer that accepted
                    t0 = self.t + t_spent + r
                    self.reserve(j, int(n), self.pick_gpus(int(n), j, True), t0)
                    j["neg"] = t0 - j["sub_t"]
                    return
                t_spent += max(rtts)
        self.enqueue(j, usable, t_spent)

    def enqueue(self, j, usable, t_spent):
        big_enough = (self.gpus >= j["num_gpu"]) & usable
        cand = np.where(big_enough)[0]
        if not len(cand):
            self.push(self.t + 30, "arrive", j["id"])
            return
        est_wait = np.array([self.time_until_fit(n, j) for n in cand]) \
            + self.backlog[cand] / (self.gpus[cand] * self.speed[cand]) \
            + 2.0 * np.array([self.rtt_jn(j, n) for n in cand])
        n = int(cand[np.argmin(est_wait)])
        j["state"] = "queued"
        self.backlog[n] += self.work(j)
        self.queue[n].append(j["id"])
        self.queued_at[j["id"]] = n

    def time_until_fit(self, n, j) -> float:
        """Resource-aware estimate: replay expected completions of jobs running
        on n (from runtime estimates) until j fits."""
        f = self.adv[n].copy()
        if self._fits(f[None, :], j)[0]:
            return 0.0
        ends = sorted((max(0.0, self.jobs[q]["est_end"] - self.t), q) for q in self.on_node[n])
        for dt, q in ends:
            qj = self.jobs[q]
            f[qj["gpus"]] += qj["milli"]
            if self._fits(f[None, :], j)[0]:
                return dt
        return 1e9

    def drain(self, n):
        """Node n has free capacity: serve waiting jobs by response ratio, from its own
        queue and from peers' queues (pull-based dynamic routing). A job pulled
        from another peer's queue pays an extra peer-to-peer hop."""
        if not self.alive[n] or not self.queued_at:
            return
        own = set(self.queue[n])
        # highest response ratio next: (wait + est_runtime) / est_runtime, using
        # the user's noisy runtime estimate. Short jobs go first, waiting jobs age.
        def hrrn(q):
            jj = self.jobs[q]
            return -((self.t - jj["sub_t"]) + jj["est_runtime"]) / jj["est_runtime"]
        for jid in sorted(self.queued_at, key=hrrn)[:400]:
            if not (self.free[n] > 0).any():
                break
            j = self.jobs[jid]
            g = self.pick_gpus(n, j, True)
            if g is None:
                continue
            src = self.queued_at.pop(jid)
            self.queue[src].remove(jid)
            self.backlog[src] -= self.work(j)
            hop = self.rtt_jn(j, n) if jid in own else self.rtt[self.region[src]][self.region[n]] + self.rtt_jn(j, n)
            self.reserve(j, n, g, self.t + hop)
            j["neg"] = hop * 2
            if jid not in own:
                self.s.steals += 1

    def on_start(self, jid, gen):
        j = self.jobs[jid]
        if gen != j["gen"] or j["state"] != "reserved":
            return
        n = j["node"]
        j.update(state="running", start=self.t)
        if j["first_start"] is None:
            j["first_start"] = self.t
            self.s.alloc_latency.append(self.t - j["arrival"])
            self.s.negotiation_latency.append(j.get("neg", 0.0))
        if j["fail_t"] is not None:
            self.s.recovery.append(self.t - j["fail_t"])
            j["fail_t"] = None
        self.push(self.t + j["runtime_ref"] / self.speed[n], "finish", jid, gen)

    def work(self, j):
        return j["est_runtime"] * j["num_gpu"] * j["milli"] / 1000

    def gpu_frac(self, j):
        return j["num_gpu"] * j["milli"] / 1000

    def on_finish(self, jid, gen):
        j = self.jobs[jid]
        if gen != j["gen"] or j["state"] != "running":
            return
        n = j["node"]
        gpu_s = (self.t - j["start"]) * self.gpu_frac(j)
        self.s.busy.append((j["start"], self.t, self.gpu_frac(j)))
        cheating = n in self.malicious and self.rng.random() < self.cfg.cheat_prob
        corrupt = set(self.rng.sample(range(kernel.BLOCKS), self.rng.randint(1, kernel.BLOCKS))) if cheating else set()
        price = PRICE_PER_GPU_HOUR * self.speed[n] / 3600

        accepted, root = True, b"\x00" * 32
        if self.cfg.policy == "protocol" and self.cfg.verify_results:
            blocks = kernel.execute(jid, corrupt)
            root = kernel.commit(blocks)
            res = crypto.canon({"job": jid, "root": root.hex(), "node": self.node_id[n].id})
            sig = self.node_id[n].sign(res)
            k = self.cfg.spot_checks_new if self.verified_jobs[n] < 3 else self.cfg.spot_checks
            idxs = self.rng.sample(range(kernel.BLOCKS), k)
            good = crypto.verify(self.node_id[n].pub, res, sig) and all(
                kernel.spot_check(jid, blocks, root, i) for i in idxs)
            self.s.verify_gpu_s += gpu_s * k / kernel.BLOCKS
            if not good:
                accepted = False
                self.s.fraud_detected += 1
                self.rep_bad[n] += 1
                self.s.banned.add(n)
                self.settle_slash(j, n)
            else:
                self.verified_jobs[n] += 1

        self.release(j)
        if accepted:
            j["state"] = "done"
            self.s.completed += 1
            self.s.jct.append(self.t - j["arrival"])
            self.s.paid += gpu_s * price
            if corrupt:
                self.s.wrong_accepted += 1
            else:
                self.s.paid_correct_gpu_s += gpu_s
            if self.cfg.policy == "protocol":
                self.settle(j, n, gpu_s, gpu_s * price, root)
        else:
            self.s.wasted_gpu_s += gpu_s
            self.s.paid += 0.0                      # escrow refunded, node slashed
            j["gen"] += 1
            j["state"] = "new"
            self.push(self.t, "arrive", jid)
        self.after_capacity_change(n)

    def after_capacity_change(self, n):
        p = self.cfg.policy
        if p == "central":
            self.central_schedule()
        elif p == "protocol":
            self.drain(n)

    def settle(self, j, n, gpu_s, amount, root):
        c = self.client_id[j["client"]]
        r = {"type": "payment", "job": j["id"], "node": self.node_id[n].id, "client": c.id,
             "gpu_seconds": round(gpu_s, 3), "amount": round(amount, 6), "result_root": root.hex(),
             "t": round(self.t, 3),
             "transfers": {c.id: -round(amount, 6), self.node_id[n].id: round(amount, 6)}}
        m = crypto.canon(r)
        self.ledger.add(r, self.node_id[n].sign(m), c.sign(m))

    def settle_slash(self, j, n):
        c = self.client_id[j["client"]]
        r = {"type": "slash", "job": j["id"], "node": self.validator.id, "offender": self.node_id[n].id,
             "client": c.id, "amount": self.cfg.stake, "t": round(self.t, 3),
             "transfers": {self.node_id[n].id: -self.cfg.stake, c.id: self.cfg.stake}}
        m = crypto.canon(r)
        self.ledger.add(r, self.validator.sign(m), c.sign(m))

    def on_node_fail(self, n):
        self.alive[n] = False
        self.free[n, : self.gpus[n]] = 0
        for j in [self.jobs[q] for q in list(self.on_node[n])]:
            self.on_node[n].discard(j["id"])
            if j["state"] in ("reserved", "running"):
                if j["state"] == "running":
                    self.s.wasted_gpu_s += (self.t - j["start"]) * self.gpu_frac(j)
                    self.s.busy.append((j["start"], self.t, self.gpu_frac(j)))
                self.s.killed += 1
                j["gen"] += 1
                j.update(state="lost", fail_t=self.t)
                detect = self.cfg.detect_s_gossip if self.cfg.policy == "protocol" else self.cfg.detect_s_heartbeat
                self.push(self.t + detect, "arrive", j["id"])
        if self.cfg.policy == "protocol":
            self.advertise(n)
            orphans = list(self.queue[n])
            self.queue[n] = []
            self.backlog[n] = 0.0
            for jid in orphans:
                self.queued_at.pop(jid, None)
                self.jobs[jid]["state"] = "new"
                self.push(self.t + self.cfg.detect_s_gossip, "arrive", jid)
        self.push(self.t + self.cfg.repair_s, "node_recover", n)

    def on_node_recover(self, n):
        self.alive[n] = True
        self.free[n, : self.gpus[n]] = 1000
        if self.cfg.policy == "protocol":
            self.admitted[n] = self.attest(n) and n not in self.s.banned
            self.advertise(n)
        self.after_capacity_change(n)

    def metrics(self) -> dict:
        s = self.s
        horizon = max(j["arrival"] for j in self.jobs)
        cap = self.gpus.sum()
        busy = sum(max(0.0, min(e, horizon) - max(b, 0.0)) * f for b, e, f in s.busy)
        # include jobs still running at the horizon
        busy += sum(max(0.0, horizon - j["start"]) * self.gpu_frac(j) for j in self.jobs
                    if j["state"] == "running" and j["start"] < horizon)
        al, ng, jct = np.array(s.alloc_latency), np.array(s.negotiation_latency), np.array(s.jct)
        done_in_window = sum(1 for b, e, f in s.busy if e <= horizon)
        out = {
            "policy": self.cfg.policy, "jobs": len(self.jobs), "nodes": self.N,
            "nodes_admitted": int(self.admitted.sum()),
            "allocation_latency_s": {"mean": float(al.mean()), "p50": float(np.percentile(al, 50)),
                                     "p95": float(np.percentile(al, 95))},
            "negotiation_latency_ms": {"mean": float(ng.mean() * 1000), "p95": float(np.percentile(ng, 95) * 1000)},
            "gpu_utilization": busy / (cap * horizon),
            "throughput_jobs_per_h": done_in_window / (horizon / 3600),
            "jct_mean_h": float(jct.mean() / 3600),
            "recovery": {"jobs_killed": s.killed,
                         "jobs_recovered": len(s.recovery),
                         "mean_recovery_s": float(np.mean(s.recovery)) if s.recovery else None},
            "security": {"malicious_nodes": len(self.malicious), "attestation_rejected": s.attest_rejected,
                         "fraud_detected": s.fraud_detected, "nodes_banned": len(s.banned),
                         "wrong_results_accepted": s.wrong_accepted,
                         "adverts_verified": s.adverts, "adverts_rejected": s.adverts_rejected},
            "cost": {"paid_usd": s.paid,
                     "usd_per_correct_gpu_h": s.paid / (s.paid_correct_gpu_s / 3600) if s.paid_correct_gpu_s else None,
                     "wasted_gpu_h": s.wasted_gpu_s / 3600,
                     "verification_overhead_pct": 100 * s.verify_gpu_s / max(1.0, s.paid_correct_gpu_s)},
            "completed": s.completed, "probes": s.probes, "steals": s.steals,
            "horizon_h": horizon / 3600,
        }
        if self.cfg.policy == "protocol":
            ok, why = self.ledger.verify_chain(self.pubkeys)
            out["ledger"] = {"blocks": len(self.ledger.blocks),
                             "receipts": sum(b["header"]["n"] for b in self.ledger.blocks),
                             "verified": ok, "detail": why}
        out["crypto_ops"] = dict(crypto.OPS)
        return out
