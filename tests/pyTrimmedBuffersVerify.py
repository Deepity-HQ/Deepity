"""FullPCN allocates only the buffers its configured features use. Run from the repo root with the built extension importable."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

L, R = dp.Linear, dp.ReLU
rng = np.random.default_rng(0)
X = rng.standard_normal((8, 12)).astype(np.float32)
Y = rng.standard_normal((8, 4)).astype(np.float32)
fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


def raises(fn, text):
    try:
        fn()
    except RuntimeError as e:
        return text in str(e)
    return False


def net(**kw):
    n = dp.FullPCN(L(12, 10), R(), L(10, 4), batch_size=8, dtype=kw.pop("dtype", "float32"))
    n.configure(learning_rate=1e-3, seed=1, **kw)
    n.train_step(X, Y, 2)
    return n


for dtype in ("float32", "float64"):
    sgd, adam = net(dtype=dtype), net(dtype=dtype, optimizer="ADAM", psi_optimizer="ADAM")
    check(f"{dtype}: ADAM after an SGD configure raises", raises(lambda: sgd.set_optimizer("ADAM"), "SGD at Compile"))
    check(f"{dtype}: psi ADAMW after an SGD configure raises", raises(lambda: sgd.set_psi_optimizer("ADAMW"), "Psi optimizer was SGD"))
    check(f"{dtype}: momentum after a no-momentum configure raises", raises(lambda: sgd.set_use_momentum(True), "momentum was off"))
    check(f"{dtype}: ePC after a no-ePC configure raises", raises(lambda: sgd.set_use_epc(True), "ePC was off"))
    sgd.set_optimizer("SGD"); sgd.set_use_momentum(False); sgd.set_use_epc(False)
    adam.set_optimizer("SGD"); adam.set_optimizer("ADAMW")
    check(f"{dtype}: SGD and off are always allowed, and Adam to SGD and back works", True)
    mom = net(dtype=dtype, use_momentum=True, use_epc=True)
    mom.set_use_momentum(False); mom.set_use_momentum(True); mom.set_use_epc(False)
    check(f"{dtype}: a feature compiled on can be switched off and on again", True)
    sgd.train_step(X, Y, 2); adam.train_step(X, Y, 2)

with tempfile.TemporaryDirectory() as tmp:
    sgd_path, adam_path = os.path.join(tmp, "sgd.safetensors"), os.path.join(tmp, "adam.safetensors")
    a, b = net(), net(optimizer="ADAM", psi_optimizer="ADAM")
    a.save_checkpoint(sgd_path); b.save_checkpoint(adam_path)
    check("an SGD checkpoint is smaller than an Adam one (no moment tensors)", os.path.getsize(sgd_path) < os.path.getsize(adam_path))
    target_sgd = net()
    target_sgd.load_checkpoint(adam_path)
    check("an Adam checkpoint loads into an SGD net (moments ignored)", True)
    target_adam = net(optimizer="ADAM", psi_optimizer="ADAM")
    try:
        target_adam.load_checkpoint(sgd_path)
        check("an SGD checkpoint cannot resume an Adam net", False)
    except Exception as e:
        check("an SGD checkpoint cannot resume an Adam net", "missing" in str(e))
    resumed = net(optimizer="ADAM", psi_optimizer="ADAM")
    resumed.load_checkpoint(adam_path)
    for _ in range(3):
        b.train_step(X, Y, 2); resumed.train_step(X, Y, 2)
    same = all(np.array_equal(np.array(p.weights), np.array(q.weights)) for p, q in zip(b.layers[:-1], resumed.layers[:-1]))
    check("an Adam checkpoint still resumes bit-identically", same)

sys.exit(1 if fails else 0)
