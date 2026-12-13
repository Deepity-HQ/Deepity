"""configure() can be called again on a built network: settings change, layers and weights stay.
Run from the repo root with the built extension importable."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


B = 4
IMG = (1, 8, 8)
lin = lambda: (dp.Linear(64, 8), dp.ReLU(), dp.Linear(8, 4))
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

for name, make in CLASSES.items():
    net = make().configure(learning_rate=0.01)
    net.train_step(X, Y, 2)
    w = np.array(net.layers[0].weights).copy()
    nlayers = len(net.layers)
    try:
        again = net.configure(learning_rate=0.02, use_cross_entropy=True)
    except Exception as ex:
        check(f"{name}: configure() twice ({type(ex).__name__}: {ex})", False)
        continue
    check(f"{name}: second configure() returns the same network", again is net)
    check(f"{name}: layers and weights are kept", len(net.layers) == nlayers and np.array_equal(w, np.array(net.layers[0].weights)))
    hp = net._current_hyperparameters()
    check(f"{name}: new settings are recorded", hp["learning_rate"] == 0.02 and hp.get("use_cross_entropy") is True)
    check(f"{name}: still trains", np.isfinite(net.train_step(X, Y, 2)))

# Settings baked at compile time cannot change; the error says so.
net = dp.FullPCN(*lin(), batch_size=B).configure(use_mu_pc_scaling=True)
try:
    net.configure(use_mu_pc_scaling=False)
    check("FullPCN: changing a baked setting raises", False)
except ValueError as ex:
    check("FullPCN: changing a baked setting raises", "use_mu_pc_scaling" in str(ex))
net.configure(use_mu_pc_scaling=True, learning_rate=0.5)
check("FullPCN: repeating the baked setting is fine", net._current_hyperparameters()["learning_rate"] == 0.5)

sys.exit(1 if fails else 0)
