import random

from gpunet import crypto, kernel
from gpunet.sim import Config, Sim
from gpunet.trace import load_jobs, load_nodes


def test_merkle_spot_check_catches_faked_block():
    blocks = kernel.execute(7)
    root = kernel.commit(blocks)
    assert all(kernel.spot_check(7, blocks, root, i) for i in range(kernel.BLOCKS))
    fake = kernel.execute(7, corrupt={5})
    froot = kernel.commit(fake)
    assert not kernel.spot_check(7, fake, froot, 5)
    assert kernel.spot_check(7, fake, froot, 6)          # untouched blocks still pass
    proof = crypto.merkle_proof(blocks, 3)
    assert not crypto.merkle_verify(blocks[4], proof, root)


def test_attestation_rejects_bad_software_and_forgery():
    rng = random.Random(0)
    ident = crypto.Identity()
    nonce = crypto.new_nonce(rng)
    good = crypto.make_attestation(ident, {"model": "T4", "gpus": 2}, next(iter(crypto.TRUSTED_SOFTWARE)), nonce)
    assert crypto.check_attestation(good, nonce) == (True, "ok")
    assert not crypto.check_attestation(good, crypto.new_nonce(rng))[0]                  # replay
    bad_sw = crypto.make_attestation(ident, {"model": "T4", "gpus": 2}, "untrusted", nonce)
    assert crypto.check_attestation(bad_sw, nonce)[1] == "untrusted software measurement"
    tampered = {"body": {**good["body"], "gpu_count": 8}, "sig": good["sig"]}            # lies about GPUs
    assert crypto.check_attestation(tampered, nonce)[1] == "bad signature"


def test_ledger_detects_tampering():
    node, client = crypto.Identity(), crypto.Identity()
    led = crypto.Ledger(block_size=2)
    for i in range(4):
        r = {"type": "payment", "job": i, "node": node.id, "client": client.id, "amount": 1.0,
             "transfers": {client.id: -1.0, node.id: 1.0}}
        m = crypto.canon(r)
        led.add(r, node.sign(m), client.sign(m))
    keys = {node.id: node.pub, client.id: client.pub}
    assert led.verify_chain(keys) == (True, "ok")
    assert led.balances[node.id] == 4.0
    led.blocks[0]["receipts"][0]["r"]["amount"] = 100.0
    assert not led.verify_chain(keys)[0]


def test_small_simulation_runs_all_policies():
    nodes = load_nodes(30)
    jobs, _ = load_jobs(nodes, target_load=2.0)
    jobs = jobs[:400]
    for p in ("baseline", "central", "protocol"):
        m = Sim(nodes, jobs, Config(policy=p, seed=1)).run().metrics()
        assert m["completed"] == 400
        assert 0 < m["gpu_utilization"] <= 1
        if p == "protocol":
            assert m["ledger"]["verified"]
            assert m["security"]["attestation_rejected"] >= 1
