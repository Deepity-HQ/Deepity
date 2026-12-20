"""GPU checks for the beta: (1) a rate changed after the CUDA graph was recorded takes effect, on every network
class, and (2) torch CUDA tensors go straight into FullPCN. Needs a CUDA build and a GPU; torch with CUDA is optional.

  python tests/pyGpuBetaVerify.py
Skipped (exit 0) when no CUDA device is usable. Set DEEPITY_TEST_DEVICE=cpu to run the logic on the CPU.
"""
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

DEVICE = os.environ.get("DEEPITY_TEST_DEVICE", "cuda")
failures = 0


def check(ok, what):
    global failures
    print(("  [PASSED] " if ok else "  [FAILED] ") + what)
    failures += not ok


conv = lambda: (dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(10, 8, 8), dp.Convolution(0, 1, 1))
dense = lambda: (dp.Linear(12, 10), dp.ReLU(), dp.Linear(10, 4))
CONV = (dp.SimpleConvolutionalPCN, dp.ConvolutionalPCN)
rng = np.random.default_rng(0)
DATA = {
    False: (rng.standard_normal((8, 12)).astype(np.float32), np.eye(4, dtype=np.float32)[rng.integers(0, 4, 8)]),
    True: (rng.standard_normal((8, 64)).astype(np.float32), np.eye(10, dtype=np.float32)[rng.integers(0, 10, 8)]),
}


def make(cls, device):
    if cls in CONV:
        net = cls(*conv(), input_shape=(1, 8, 8), batch_size=8, device=device)
        extra: dict[str, Any] = dict(optimizer="SGD") if cls is dp.SimpleConvolutionalPCN else dict(precision_rate=0.0)
        return net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, **extra)
    net = cls(*dense(), batch_size=8, device=device)
    return net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, optimizer="SGD")


def weights(net):
    return [np.array(layer.weights).copy() for layer in net.layers if layer.weights is not None and np.size(layer.weights)]


try:
    probe = make(dp.FullPCN, DEVICE)
    probe.predict(np.zeros((8, 12), np.float32), 1)
except Exception as error:  # noqa: BLE001
    print(f"SKIPPED: no usable {DEVICE} device ({type(error).__name__}: {str(error)[:100]})")
    sys.exit(0)

# 1. SGD bakes the learning rate into the recorded graph, so the setter has to make the network record it again.
for cls in (dp.FullPCN, dp.DKPPCN, dp.SimplePCN, dp.GaussSeidelPCN, dp.SequentialPCN, dp.SimpleConvolutionalPCN, dp.ConvolutionalPCN):
    print(f"--- {cls.__name__}: rate change after the graph is recorded ({DEVICE}) ---")
    x, y = DATA[cls in CONV]
    net = make(cls, DEVICE)
    for _ in range(3):  # the first call records the graph, the rest replay it
        net.train_step(x, y, 2)
    net.set_learning_rate(0.0)
    if hasattr(net, "set_feedback_rate"):  # the feedback weights Psi move with their own rate
        net.set_feedback_rate(0.0)
    before = weights(net)
    net.train_step(x, y, 2)
    still = max(float(np.abs(a - b).max()) for a, b in zip(before, weights(net)))
    check(still < 1e-7, f"learning rate 0 after replay leaves the weights alone (largest change {still:.1e})")
    net.set_learning_rate(0.05)
    if hasattr(net, "set_feedback_rate"):
        net.set_feedback_rate(0.05)
    before = weights(net)
    net.train_step(x, y, 2)
    moved = max(float(np.abs(a - b).max()) for a, b in zip(before, weights(net)))
    check(moved > 1e-6, f"restoring the rate trains again (largest change {moved:.1e})")

# 2. torch CUDA tensors into FullPCN, no host round trip
print("--- FullPCN: torch CUDA tensors ---")
try:
    import torch  # pyright: ignore[reportMissingImports]
except ImportError:
    torch = None
if DEVICE != "cuda":
    print("SKIPPED: the torch check is for DEVICE=cuda")
elif torch is None:
    print("SKIPPED: torch is not installed here (submit with INSTALL_TORCH=1 to add it)")
elif not torch.cuda.is_available():
    print(f"SKIPPED: torch {torch.__version__} is installed but sees no CUDA device (a CPU-only build?)")
else:
    x, y = DATA[False]
    a = dp.FullPCN(*dense(), batch_size=8, device="cuda").configure(learning_rate=0.05, lmbda=0.0, seed=1)
    b = dp.FullPCN(*dense(), batch_size=8, device="cuda").configure(learning_rate=0.05, lmbda=0.0, seed=1)
    check(all(np.array_equal(p, q) for p, q in zip(weights(a), weights(b))), "two networks with the same seed start equal")
    xt = torch.from_numpy(x).cuda() * 1.0  # a fresh kernel on torch's stream, so the handoff has to wait for it
    yt = torch.from_numpy(y).cuda() * 1.0
    pa = np.array(a.predict(x, 2))
    pb = np.array(b.predict(xt, 2))
    check(np.allclose(pa, pb, atol=1e-5), f"predict on a CUDA tensor matches numpy (max difference {np.abs(pa - pb).max():.1e})")
    for _ in range(3):
        a.train_step(x, y, 2)
        b.train_step(xt, yt, 2)
    diff = max(float(np.abs(p - q).max()) for p, q in zip(weights(a), weights(b)))
    check(diff < 1e-4, f"train_step on CUDA tensors matches numpy (largest weight difference {diff:.1e})")

print("PASSED" if not failures else f"FAILED: {failures} check(s)")
sys.exit(1 if failures else 0)
