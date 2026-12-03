"""Cryptographic layer (real primitives: Ed25519 + SHA-256).

See docs/design.md for details.
"""
from __future__ import annotations

import hashlib
import json
import os

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

OPS = {"sign": 0, "verify": 0, "hash": 0}


def H(*parts: bytes) -> bytes:
    OPS["hash"] += 1
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


class Identity:
    def __init__(self, seed: bytes | None = None):
        self._sk = Ed25519PrivateKey.from_private_bytes(seed) if seed else Ed25519PrivateKey.generate()
        self.pub = self._sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.id = H(self.pub).hex()[:16]

    def sign(self, msg: bytes) -> bytes:
        OPS["sign"] += 1
        return self._sk.sign(msg)


def verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    OPS["verify"] += 1
    try:
        Ed25519PublicKey.from_public_bytes(pub).verify(sig, msg)
        return True
    except InvalidSignature:
        return False


def merkle_root(leaves: list[bytes]) -> bytes:
    level = [H(b"\x00", l) for l in leaves] or [H(b"")]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [H(b"\x01", level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: list[bytes], idx: int) -> list[tuple[bytes, bool]]:
    level = [H(b"\x00", l) for l in leaves]
    proof = []
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = idx ^ 1
        proof.append((level[sib], sib < idx))
        level = [H(b"\x01", level[i], level[i + 1]) for i in range(0, len(level), 2)]
        idx //= 2
    return proof


def merkle_verify(leaf: bytes, proof, root: bytes) -> bool:
    h = H(b"\x00", leaf)
    for sib, sib_is_left in proof:
        h = H(b"\x01", sib, h) if sib_is_left else H(b"\x01", h, sib)
    return h == root


TRUSTED_SOFTWARE = {H(b"gpunet-runtime-1.4.2|cuda-12.4|driver-550").hex()}


def make_attestation(ident: Identity, node_info: dict, software_hash: str, nonce: bytes) -> dict:
    body = {"node_id": ident.id, "pubkey": ident.pub.hex(), "gpu_model": node_info["model"],
            "gpu_count": node_info["gpus"], "software_hash": software_hash, "nonce": nonce.hex()}
    return {"body": body, "sig": ident.sign(canon(body)).hex()}


def check_attestation(att: dict, nonce: bytes) -> tuple[bool, str]:
    b = att["body"]
    if b["nonce"] != nonce.hex():
        return False, "stale nonce"
    if H(bytes.fromhex(b["pubkey"])).hex()[:16] != b["node_id"]:
        return False, "node id does not match key"
    if not verify(bytes.fromhex(b["pubkey"]), canon(b), bytes.fromhex(att["sig"])):
        return False, "bad signature"
    if b["software_hash"] not in TRUSTED_SOFTWARE:
        return False, "untrusted software measurement"
    return True, "ok"


def new_nonce(rng) -> bytes:
    return bytes(rng.getrandbits(8) for _ in range(16))


class Ledger:
    """Hash-chained blocks of doubly-signed receipts."""

    def __init__(self, block_size: int = 100):
        self.blocks: list[dict] = []
        self.pending: list[dict] = []
        self.block_size = block_size
        self.balances: dict[str, float] = {}

    def add(self, receipt: dict, node_sig: bytes, client_sig: bytes) -> None:
        self.pending.append({"r": receipt, "ns": node_sig.hex(), "cs": client_sig.hex()})
        for who, amt in receipt.get("transfers", {}).items():
            self.balances[who] = self.balances.get(who, 0.0) + amt
        if len(self.pending) >= self.block_size:
            self.seal()

    def seal(self) -> None:
        if not self.pending:
            return
        prev = self.blocks[-1]["hash"] if self.blocks else "0" * 64
        root = merkle_root([canon(x) for x in self.pending]).hex()
        header = {"height": len(self.blocks), "prev": prev, "receipts_root": root, "n": len(self.pending)}
        self.blocks.append({"header": header, "hash": H(canon(header)).hex(), "receipts": self.pending})
        self.pending = []

    def verify_chain(self, pubkeys: dict[str, bytes]) -> tuple[bool, str]:
        prev = "0" * 64
        for b in self.blocks:
            h = b["header"]
            if h["prev"] != prev or H(canon(h)).hex() != b["hash"]:
                return False, f"broken chain at {h['height']}"
            if merkle_root([canon(x) for x in b["receipts"]]).hex() != h["receipts_root"]:
                return False, f"bad receipts root at {h['height']}"
            for x in b["receipts"]:
                r = x["r"]
                m = canon(r)
                if not (verify(pubkeys[r["node"]], m, bytes.fromhex(x["ns"])) and
                        verify(pubkeys[r["client"]], m, bytes.fromhex(x["cs"]))):
                    return False, f"bad receipt signature in block {h['height']}"
            prev = b["hash"]
        return True, "ok"
