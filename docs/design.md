# Design notes

## `gpunet/crypto.py`

Cryptographic layer (real primitives: Ed25519 + SHA-256).

* Identity           - Ed25519 keypair per node and per client.
* Attestation        - challenge-response join: the node signs
                       {node_id, pubkey, gpu_model, gpu_count, software_hash, nonce}
                       and must answer a proof-of-compute challenge block.
                       (A production network would add a TEE / GPU quote here.)
* Signed adverts     - capacity adverts gossiped between peers are signed and
                       rejected if the signature or attestation id is wrong.
* Result commitments - output split into blocks, committed with a Merkle root
                       that the node signs; verifiers spot-check random blocks
                       with Merkle inclusion proofs.
* Settlement ledger  - receipts signed by node and client, batched into
                       hash-chained blocks with a Merkle root of receipts.

## `gpunet/kernel.py`

Deterministic 'inference' kernel used as the job payload.

A job's output is BLOCKS blocks; block b is a small seeded matmul + tanh
(a stand-in for one slice of a forward pass). Honest nodes compute every
block; a dishonest node fakes some blocks. Each block is hashed, the hashes
are Merkle-committed and the node signs the root. A verifier re-computes a
random block and checks it against the root with a Merkle proof, so it
costs 1/BLOCKS of the job instead of a full re-run.

## `gpunet/sim.py`

Discrete-event simulator of a decentralized GPU compute network.

Three allocation policies run on identical inputs (same trace, nodes,
failure schedule and malicious nodes):

  baseline  random peer probing: a client asks random peers one at a time
            (one RTT each) until one has room, first-fit GPU placement,
            back-off and retry when K probes fail; no attestation, no result
            verification.
  central   reference point only: an omniscient central coordinator with a
            global FIFO queue + backfill and first-fit placement. Not
            decentralized; shows what perfect information buys.
  protocol  this project:
            * discovery    signed capacity adverts gossiped between peers
                           (view is a few seconds stale); every advert's
                           Ed25519 signature is verified before use
            * selection    local scoring (best-fit packing of fractional GPUs,
                           GPU speed, RTT, reputation) then parallel
                           reservation requests to the top-d peers
            * queues       if nothing fits, the job joins the queue of the
                           peer with the least expected wait (queue balancing)
            * routing      when a peer frees capacity it backfills its own
                           queue, then pulls fitting jobs from other peers'
                           queues (dynamic routing / work stealing)
            * security     attested join, signed results, Merkle spot-checks,
                           slashing + ban, doubly-signed settlement receipts

## `gpunet/trace.py`

Workload and node pool from the Alibaba GPU trace (cluster-trace-gpu-v2023,
the 'openb' trace used in the FGD scheduling paper, USENIX ATC '23).

Jobs: every pod that requests a GPU (7,064 of 8,152). Per job we keep the
real GPU request (num_gpu, gpu_milli: 1000 = a whole GPU, <1000 = a share of
one GPU), creation time, run time (deletion - scheduled, capped at 24 h) and
QoS class.

Nodes: a seeded sample of the 1,213 real GPU nodes (keeps the real mix of
GPU models and GPUs per node). Placed in 6 regions.

Prefix: the first 25 pods are spread over ~100 days before arrivals become
dense; replay starts at pod 26 (7,039 jobs).

Load: the trace spans ~149 days on a cluster 8x larger than our sample, so
inter-arrival times are compressed by a factor chosen to hit a target
offered load (default 0.85). Run times are not compressed.

## `scripts/run_benchmark.py`

Benchmark baseline vs central-reference vs protocol on the Alibaba trace.

    python scripts/run_benchmark.py                  # main load x 3 seeds + saturated load
    python scripts/run_benchmark.py --seeds 0 --loads 2.5

Main load (2.5) gives ~73% measured GPU utilization: contended but not saturated.
Saturated load (5.0) is where throughput/utilization differences can appear.
