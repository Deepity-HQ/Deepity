"""Softmax cross-entropy error on the output layer, for every network class that has it.

1. With one weight layer a train_step must move W by the plain run's factor times (y - softmax(mu))^T x,
   the exact cross-entropy gradient, where the plain run moves it by that factor times (y - mu)^T x.
2. With a hidden layer it must learn a separable 4-class problem.
3. The setting must survive save and load.
Run from the repo root with the built extension importable."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


def softmax(m):
    e = np.exp(m - m.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


B, CLASSES = 16, 4
rng = np.random.default_rng(0)


def blobs(size, n=B):
    """n samples of `size` features, class k lifting every feature in its own quarter."""
    labels = rng.integers(0, CLASSES, n)
    x = rng.normal(0.0, 0.3, (n, size)).astype(np.float32)
    quarter = size // CLASSES
    for i, k in enumerate(labels):
        x[i, k * quarter : (k + 1) * quarter] += 1.5
    return x, np.eye(CLASSES, dtype=np.float32)[labels], labels


# name, builder(hidden: bool), configure kwargs, input width
IMG = (1, 8, 8)
FAMILIES = {
    "SimplePCN": (lambda h: dp.SimplePCN(*((dp.Linear(64, 24), dp.ReLU(), dp.Linear(24, 4)) if h else (dp.Linear(64, 4),)), batch_size=B), dict(learning_rate=0.05, lmbda=0.0)),
    "SequentialPCN": (lambda h: dp.SequentialPCN(*((dp.Linear(64, 24), dp.ReLU(), dp.Linear(24, 4)) if h else (dp.Linear(64, 4),)), batch_size=B), dict(learning_rate=0.05, lmbda=0.0, precision_rate=0.0)),
    "GaussSeidelPCN": (lambda h: dp.GaussSeidelPCN(*((dp.Linear(64, 24), dp.ReLU(), dp.Linear(24, 4)) if h else (dp.Linear(64, 4),)), batch_size=B), dict(learning_rate=0.05, lmbda=0.0)),
    "DKPPCN": (lambda h: dp.DKPPCN(*((dp.Linear(64, 24), dp.ReLU(), dp.Linear(24, 4)) if h else (dp.Linear(64, 4),)), batch_size=B), dict(learning_rate=0.05, lmbda=0.0)),
    "FullPCN": (lambda h: dp.FullPCN(*((dp.Linear(64, 24), dp.ReLU(), dp.Linear(24, 4)) if h else (dp.Linear(64, 4),)), batch_size=B), dict(learning_rate=0.05, lmbda=0.0, seed=1)),
    "SimpleConvolutionalPCN": (lambda h: dp.SimpleConvolutionalPCN(*((dp.Convolution(6, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(4, 8, 8)) if h else (dp.Convolution(4, 8, 8),)), input_shape=IMG, batch_size=B), dict(learning_rate=0.05, lmbda=0.0)),
    "ConvolutionalPCN": (lambda h: dp.ConvolutionalPCN(*((dp.Convolution(6, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(4, 8, 8)) if h else (dp.Convolution(4, 8, 8),)), input_shape=IMG, batch_size=B), dict(learning_rate=0.05, lmbda=0.0, precision_rate=0.0)),
}

X, Y, _ = blobs(64)
for name, (make, kw) in FAMILIES.items():
    def one_step(ce):
        net = make(False).configure(**kw, use_cross_entropy=ce)
        if name != "FullPCN":
            net.randomize_weights(3)
        w0 = np.array(net.layers[0].weights).reshape(CLASSES, 64).copy()
        net.train_step(X, Y, 1)
        return w0, np.array(net.layers[0].weights).reshape(CLASSES, 64) - w0

    w0, d_plain = one_step(False)
    _, d_ce = one_step(True)
    mu = X @ w0.T  # biases start at zero
    g_plain, g_ce = (Y - mu).T @ X, (Y - softmax(mu)).T @ X
    scale = (d_plain * g_plain).sum() / (g_plain * g_plain).sum()
    err = np.abs(d_ce - scale * g_ce).max() / np.abs(d_ce).max()
    check(f"{name}: one step is the exact cross-entropy gradient (err {err:.1e})", err < 1e-3 and not np.allclose(d_ce, d_plain, atol=1e-6))

for name, (make, kw) in FAMILIES.items():
    # The zero-initialised settling networks need many settling steps, a real inference rate (SimplePCN
    # defaults to 1e-4) and a small learning rate to learn this.
    net = make(True).configure(**{**kw, "learning_rate": 0.02, "inference_rate": 0.1}, use_cross_entropy=True)
    if name != "FullPCN":
        net.randomize_weights(5)
    for _ in range(600):
        x, y, _ = blobs(64)
        net.train_step(x, y, 40)
    x, _, labels = blobs(64)
    acc = float((np.argmax(np.asarray(net.predict(x, 40)), axis=1) == labels).mean())
    check(f"{name}: learns four blobs through a hidden layer (accuracy {acc:.2f})", acc > 0.9)

with tempfile.TemporaryDirectory() as tmp:
    for name, (make, kw) in FAMILIES.items():
        net = make(False).configure(**kw, use_cross_entropy=True)
        path = os.path.join(tmp, name + ".safetensors")
        net.save(path)
        again = dp.load(path)
        check(f"{name}: use_cross_entropy survives save and load", bool(again._current_hyperparameters()["use_cross_entropy"]))

sys.exit(1 if fails else 0)
