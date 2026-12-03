"""Deterministic 'inference' kernel used as the job payload.

See docs/design.md for details.
"""
from __future__ import annotations

import numpy as np

from .crypto import H, merkle_proof, merkle_root, merkle_verify

BLOCKS = 32
DIM = 48


def compute_block(job_id: int, b: int) -> bytes:
    rng = np.random.default_rng((job_id * 1_000_003 + b) & 0xFFFFFFFF)
    x = rng.standard_normal((DIM, DIM)).astype(np.float32)
    w = rng.standard_normal((DIM, DIM)).astype(np.float32) / np.sqrt(DIM)
    y = np.tanh(x @ w)
    return H(np.round(y, 4).tobytes())


def execute(job_id: int, corrupt: set[int] | None = None) -> list[bytes]:
    corrupt = corrupt or set()
    return [H(b"fake", job_id.to_bytes(8, "big"), bytes([b])) if b in corrupt else compute_block(job_id, b)
            for b in range(BLOCKS)]


def commit(blocks: list[bytes]) -> bytes:
    return merkle_root(blocks)


def spot_check(job_id: int, blocks: list[bytes], root: bytes, idx: int) -> bool:
    """Node reveals block idx + proof; verifier recomputes and checks both."""
    proof = merkle_proof(blocks, idx)
    return merkle_verify(blocks[idx], proof, root) and blocks[idx] == compute_block(job_id, idx)
