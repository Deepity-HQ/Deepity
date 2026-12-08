"""A seed must give the same weights at any thread count. Run from the repo root with the built extension importable."""
import hashlib
import os
import subprocess
import sys

CHILD = """
import hashlib, sys
import numpy as np
sys.path.insert(0, ".")
import deepity as dp
net = dp.FullPCN(dp.Linear(64, 300), dp.ReLU(), dp.Linear(300, 10), batch_size=4).configure(seed=7)
simple = dp.SimplePCN(dp.Linear(64, 300), dp.ReLU(), dp.Linear(300, 10), batch_size=4).configure(seed=7)
wide = dp.FullPCN(dp.Linear(64, 300), dp.ReLU(), dp.Linear(300, 10), batch_size=4, dtype="float64").configure(seed=7)
uni = dp.FullPCN(dp.Linear(64, 300), dp.ReLU(), dp.Linear(300, 10), batch_size=4).configure(seed=7)
uni.randomize_weights(5, "uniform(-0.3,0.3)")
nrm = dp.SimplePCN(dp.Linear(64, 300), dp.ReLU(), dp.Linear(300, 10), batch_size=4).configure(seed=7)
nrm.randomize_weights(5, "normal(0,1)")
h = hashlib.sha256()
for n in (net, simple, wide, uni, nrm):
    for layer in n.layers:
        h.update(np.ascontiguousarray(np.array(layer.weights)).tobytes())
print(h.hexdigest())
"""


def digest(threads: int) -> str:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


results = {t: digest(t) for t in (1, 2, 3, 7)}
ok = len(set(results.values())) == 1
print(("PASSED" if ok else "FAILED") + ": the same seed gives the same weights at 1, 2, 3 and 7 threads (float32 and float64, normal and uniform)")
if not ok:
    for t, d in results.items():
        print(f"  {t} threads: {d[:16]}")
    sys.exit(1)
