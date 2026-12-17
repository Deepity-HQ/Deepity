"""DLPack input: every wrapper class takes any object exporting __dlpack__ (torch, JAX, ...) and gives the
same result as numpy. Uses small stand-in exporters, and real torch/JAX arrays when they are installed.
Run from the repo root with the built extension importable."""
import io
import contextlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity._interop import is_cuda_array, to_numpy  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


class Exporter:
    """Anything with __dlpack__ and __dlpack_device__ and nothing else, like a JAX array."""

    def __init__(self, array):
        self.array = array

    def __dlpack__(self, **kwargs):
        return self.array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()


def readonly(array):
    view = array.view()
    view.flags.writeable = False
    return view


B = 8
IMG = (1, 8, 8)
lin = lambda: (dp.Linear(64, 16), dp.ReLU(), dp.Linear(16, 4))
cnv = lambda: (dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(4, 8, 8))
CLASSES = {
    "SimplePCN": lambda: dp.SimplePCN(*lin(), batch_size=B),
    "SequentialPCN": lambda: dp.SequentialPCN(*lin(), batch_size=B),
    "GaussSeidelPCN": lambda: dp.GaussSeidelPCN(*lin(), batch_size=B),
    "DKPPCN": lambda: dp.DKPPCN(*lin(), batch_size=B),
    "FullPCN": lambda: dp.FullPCN(*lin(), batch_size=B),
    "SimpleConvolutionalPCN": lambda: dp.SimpleConvolutionalPCN(*cnv(), input_shape=IMG, batch_size=B),
    "ConvolutionalPCN": lambda: dp.ConvolutionalPCN(*cnv(), input_shape=IMG, batch_size=B),
}
rng = np.random.default_rng(0)
X = rng.normal(size=(B, 64)).astype(np.float32)
Y = np.eye(4, dtype=np.float32)[rng.integers(0, 4, B)]

# to_numpy itself
shared = to_numpy(Exporter(X), np.float32)
check("to_numpy shares memory with a float32 exporter", np.shares_memory(shared, X))
check("to_numpy converts the dtype of an exporter", to_numpy(Exporter(X.astype(np.float64)), np.float32).dtype == np.float32)
check("to_numpy accepts a Python list", np.array_equal(to_numpy([[1.0, 2.0]], np.float32), [[1.0, 2.0]]))
try:
    ro = to_numpy(Exporter(readonly(X)), np.float32)
    check("a read-only exporter comes back writable", ro.flags.writeable and np.array_equal(ro, X))
except BufferError:
    print("SKIPPED: this numpy cannot export read-only arrays through DLPack")
check("a numpy array reports no CUDA device", not is_cuda_array(X))
check("an exporter on the CPU reports no CUDA device", not is_cuda_array(Exporter(X)))


def make_net(make):
    net = make().configure(learning_rate=0.01)
    net.randomize_weights(3)
    return net


def run(make, wrap):
    net = make_net(make)
    out = np.array(net.predict(wrap(X), 2))
    loss = net.train_step(wrap(X), wrap(Y), 2)
    with contextlib.redirect_stdout(io.StringIO()):
        net.fit(wrap(X), wrap(Y), 1, seed=1)
    return out, np.array(net.layers[0].weights).copy()


WRAPPERS = {"an exporter": Exporter, "a float64 exporter": lambda a: Exporter(a.astype(np.float64))}
try:
    import torch  # pyright: ignore[reportMissingImports]

    WRAPPERS["a torch tensor"] = torch.from_numpy
except ImportError:
    print("SKIPPED: torch not installed")
try:
    import jax.numpy as jnp  # pyright: ignore[reportMissingImports]

    WRAPPERS["a JAX array"] = jnp.asarray
except ImportError:
    print("SKIPPED: jax not installed")

for name, make in CLASSES.items():
    make.__name__ = name
    ref_out, ref_w = run(make, lambda a: a)
    for label, wrap in WRAPPERS.items():
        out, w = run(make, wrap)
        check(f"{name}: predict, train_step and fit take {label}", np.allclose(out, ref_out, atol=1e-6) and np.allclose(w, ref_w, atol=1e-6))

print(f"\n{len(fails)} failed" if fails else "\nAll passed")
sys.exit(1 if fails else 0)
