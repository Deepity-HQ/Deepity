"""fit(): seed and verbose, and one signature across every wrapper class.
Run from the repo root with the built extension importable."""
import inspect
import os
import sys
import io
import contextlib
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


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
X = rng.normal(size=(32, 64)).astype(np.float32)
Y = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 32)]


def weights(net):
    return np.array(net.layers[0].weights).copy()


def trained(make, **kw):
    net = make().configure(learning_rate=0.01)
    if hasattr(net, "randomize_weights") and make.__name__ != "FullPCN":
        net.randomize_weights(2)
    with contextlib.redirect_stdout(io.StringIO()):
        net.fit(X, Y, 2, **kw)
    return weights(net)


for name, make in CLASSES.items():
    params = inspect.signature(getattr(dp, name).fit).parameters
    check(f"{name}: fit takes inference_steps, seed, verbose", all(k in params for k in ("inference_steps", "seed", "verbose")))
    check(f"{name}: inference_steps defaults to 1", params["inference_steps"].default == 1)
    state = np.random.get_state()[1].copy()
    a = trained(make, seed=7)
    check(f"{name}: fit leaves the global numpy RNG alone", np.array_equal(state, np.random.get_state()[1]))
    b = trained(make, seed=7)
    check(f"{name}: same seed gives the same weights", np.array_equal(a, b))
    c = trained(make, seed=8)
    check(f"{name}: a different seed changes the order", not np.array_equal(a, c))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = trained(make, seed=7, steps=1)
    check(f"{name}: steps= still works but warns", np.array_equal(a, d) and any(issubclass(x.category, DeprecationWarning) for x in w))
    buf = io.StringIO()
    net = make().configure(learning_rate=0.01)
    with contextlib.redirect_stdout(buf):
        net.fit(X, Y, 1, verbose=False)
    check(f"{name}: verbose=False prints nothing", buf.getvalue() == "")

sys.exit(1 if fails else 0)
