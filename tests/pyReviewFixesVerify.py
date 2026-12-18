"""Fixes from the 0.1.0a9 cloud review: graph invalidation hook, FullPCN with zero settling steps, a rejected
late ePC enable, old GaussSeidelPCN files, stored legacy distributions, and an atomic FullPCN reconfigure.
Run from the repo root with the built extension importable."""
import os
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity._serialization import build_metadata, shard_bytes  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


B = 8
lin = lambda: (dp.Linear(16, 12), dp.ReLU(), dp.Linear(12, 8), dp.ReLU(), dp.Linear(8, 4))
cnv = lambda: (dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(4, 8, 8))
rng = np.random.default_rng(0)
X1, X2 = (rng.normal(size=(B, 16)).astype(np.float32) for _ in range(2))
Y1, Y2 = (np.eye(4, dtype=np.float32)[rng.integers(0, 4, B)] for _ in range(2))
tmp = tempfile.mkdtemp()

# 1. every wrapper class can drop its captured graphs (a no-op on CPU), and rate setters still work
classes = {
    "SimplePCN": lambda: dp.SimplePCN(*lin(), batch_size=B),
    "SequentialPCN": lambda: dp.SequentialPCN(*lin(), batch_size=B),
    "GaussSeidelPCN": lambda: dp.GaussSeidelPCN(*lin(), batch_size=B),
    "DKPPCN": lambda: dp.DKPPCN(*lin(), batch_size=B),
    "FullPCN": lambda: dp.FullPCN(*lin(), batch_size=B),
    "SimpleConvolutionalPCN": lambda: dp.SimpleConvolutionalPCN(*cnv(), input_shape=(1, 8, 8), batch_size=B),
    "ConvolutionalPCN": lambda: dp.ConvolutionalPCN(*cnv(), input_shape=(1, 8, 8), batch_size=B),
}
for name, make in classes.items():
    net = make().configure(learning_rate=0.01)
    try:
        net.invalidate_captured_graphs()
        net.set_learning_rate(0.02)
        net.set_inference_rate(0.05)
        ok = True
    except Exception as error:  # noqa: BLE001
        print(error)
        ok = False
    check(f"{name}: invalidate_captured_graphs() exists and the rate setters run", ok)

# 2. FullPCN with no settling steps must not train on the previous batch's hidden errors: the result must
# equal the one after an explicit reset_state() first (which is what zeroes them)
def zero_step(reset):
    net = dp.FullPCN(*lin(), batch_size=B).configure(learning_rate=0.05, lmbda=0.0, seed=1)
    net.train_step(X1, Y1, 3)
    if reset:
        net._impl.reset_state()
    net.train_step(X2, Y2, 0)
    return [np.array(layer.weights).copy() for layer in net.layers]


a, b = zero_step(False), zero_step(True)
check("FullPCN: inference_steps=0 gives the same weights as a reset first", all(np.array_equal(x, y) for x, y in zip(a, b)))

# 3. a rejected late ePC enable leaves the network usable
net = dp.FullPCN(*lin(), batch_size=B).configure(learning_rate=0.01, seed=1)
try:
    net.set_use_epc(True)
    rejected = False
except RuntimeError:
    rejected = True
check("FullPCN: enabling ePC late is rejected", rejected)
loss = net.train_step(X1, Y1, 2)
check("FullPCN: training still works after the rejected enable", np.isfinite(loss))

# 4. an old GaussSeidelPCN file (no terminal layer marker) is refused, a new one loads
net = dp.GaussSeidelPCN(*lin(), batch_size=B).configure(learning_rate=0.01)
net.randomize_weights(1)
path = os.path.join(tmp, "gs_new.safetensors")
net.save(path)
check("GaussSeidelPCN: a current file loads", dp.load(path) is not None)
old = os.path.join(tmp, "gs_old.safetensors")
net._save(old, build_metadata(net, "GaussSeidelPCN", net._current_hyperparameters(), None), shard_bytes(old, None))
try:
    dp.load(old)
    refused = False
except ValueError as error:
    refused = "terminal layer" in str(error)
check("GaussSeidelPCN: a file saved without the terminal layer is refused", refused)

# 5. a stored legacy weight distribution no longer breaks an inference-only load
net = dp.FullPCN(*lin(), batch_size=B).configure(learning_rate=0.01, seed=1)
net._flags["dist"] = "uniform"
path = os.path.join(tmp, "dist.safetensors")
net.save(path, for_inference=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    loaded = dp.load(path)
check("FullPCN: a stored bare 'uniform' loads with a warning", any("uniform" in str(w.message) for w in caught))
check("FullPCN: and predicts the same", np.allclose(np.array(loaded.predict(X1, 2)), np.array(net.predict(X1, 2)), atol=1e-6))

# 6. a rejected FullPCN reconfigure changes nothing
net = dp.FullPCN(*lin(), batch_size=B).configure(learning_rate=0.01, seed=1)
before = net._current_hyperparameters()
try:
    net.configure(learning_rate=0.5, inference_rate=0.3, optimizer="ADAM")
    raised = False
except RuntimeError:
    raised = True
check("FullPCN: switching to ADAM on an SGD build is rejected", raised)
check("FullPCN: the rejected configure() left every setting as it was", net._current_hyperparameters() == before)

print(f"\n{len(fails)} failed" if fails else "\nAll passed")
sys.exit(1 if fails else 0)
