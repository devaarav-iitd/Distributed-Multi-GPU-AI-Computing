# Decentralized AI Compute Protocol for Distributed Multi-GPU Computing

A peer-to-peer protocol for finding, scheduling, verifying and paying for GPU
inference jobs across independent nodes. It is evaluated by replaying a
**real production GPU trace** through a discrete-event simulator. All
cryptography is real (Ed25519, SHA-256 Merkle trees, hash-chained ledger).
The job payload is a real deterministic compute kernel, so result
verification is genuine.

## Workload (real data)

The workload is the Alibaba `cluster-trace-gpu-v2023` "openb" trace
(`data/`), the trace used in the FGD GPU-scheduling paper (USENIX ATC '23).

- **Jobs:** 7,039 GPU pods with their real requests. These include
  fractional-GPU jobs (3,069 ask for part of one GPU) and 1, 2, 4 and 8-GPU
  jobs, each with its real runtime (capped at 24 h).
- **Nodes:** 150 nodes sampled from the 1,213 real GPU nodes, keeping the real
  model mix (G2, T4, P100, V100, A10, G3). They are spread across 6 regions with
  5–220 ms RTTs.
- **Arrivals:** inter-arrival times are compressed so the network is
  contended. At load factor 2.5, measured utilization is about 73%; at 5.0 the
  network is saturated. The trace's sparse first 25 pods are skipped.
- **Runtime estimates:** schedulers see a noisy estimate (log-normal, σ=0.5),
  never the true runtime.
- **Failures and attackers** are the same for every policy at a given seed:
  - about 10% of nodes fail once and are repaired after 30 min
  - 4% of nodes are malicious and fake 60% of their results
  - 2 nodes run unapproved software

## Policies compared

| | baseline | central (reference only) | **protocol** |
|---|---|---|---|
| discovery | random peer probing, 1 RTT per probe, up to 8 probes, then a 15 s back-off | omniscient coordinator | signed capacity adverts gossiped between peers (view ~3 s stale) |
| selection | first peer that fits, first-fit GPUs | first-fit, global FIFO + backfill | local score (best-fit packing, GPU speed, RTT, reputation), parallel reservations to the top 3 peers |
| waiting | retry loop | global queue | queue of the peer with the least expected wait, based on running jobs' estimated end times |
| routing | none | none | a peer that frees capacity pulls jobs from any peer's queue, highest response ratio first |
| failure detection | 60 s heartbeat | 60 s heartbeat | 10 s gossip heartbeat, queued jobs re-routed |
| security | none | none | attested join, signed adverts and results, Merkle spot-checks, slash + ban, signed settlement |

## Security protocol

1. **Attestation on join and on rejoin.** The node signs
   `{node_id, pubkey, gpu_model, gpu_count, software_hash, nonce}` and answers
   a proof-of-compute challenge. Replays, key mismatches, tampered fields and
   unapproved software are rejected. A production network would add a TEE or
   GPU attestation quote at this step.
2. **Signed adverts.** Every capacity advert carries an Ed25519 signature,
   which is checked before the advert is used.
3. **Result validation.** The output is split into 32 blocks and committed
   with a Merkle root, which the node signs. The verifier recomputes 1 random
   block, or 4 for nodes with fewer than 3 verified jobs, and checks its
   Merkle proof. That costs about 3% of the job instead of a full re-run.
4. **Settlement.**
   - Each payment receipt is signed by both node and client.
   - Fraud triggers a slash receipt signed by a validator and the client.
   - Receipts are batched into hash-chained blocks with Merkle roots, and the
     whole chain is re-verified at the end of a run.

## Step by step

1. **Get the code and enter the folder**
   ```bash
   git clone https://github.com/devaarav-iitd/Distributed-Multi-GPU-AI-Computing.git
   cd Distributed-Multi-GPU-AI-Computing
   ```
2. **Create a virtual environment and install dependencies** (Python 3.10+)
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate        # macOS / Linux
   pip install -r requirements.txt
   ```
3. **Run the tests**
   ```bash
   python -m pytest -q
   ```
4. **Run the benchmark** (no API key or GPU needed)
   ```bash
   python scripts/run_benchmark.py                          # load 2.5 x 3 seeds + load 5.0, ~4 min
   python scripts/run_benchmark.py --seeds 0 --loads 2.5    # one quick run
   ```
5. **Read the results** in `results/benchmark.json`: `summary` has each policy
   averaged over seeds plus `protocol_vs_baseline`; `protocol_security` has
   fraud caught, attestation rejections and the ledger check.


Metrics reported:
- allocation latency: mean, p50 and p95 from arrival to start, plus negotiation-only latency
- GPU utilization
- throughput (jobs per hour)
- job completion time (JCT)
- recovery time after node failures
- fraud detected and wrong results accepted
- $ per correct GPU-hour
- verification overhead

## Limits

- **This is a simulator, not a deployment.** Network delays, failure rates
  and attacker behaviour are model assumptions, so the results depend on
  them. Only the workload is real.
- **"GPUs" don't run on real GPUs.** Compute time comes from the trace, and
  the verification kernel runs on CPU.
