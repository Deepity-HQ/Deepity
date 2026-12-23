"""A streaming GraphModel's update follows the gradient of one sample with the carried state held fixed.

The reference is the closed-form gradient of 1/2 ||y - out||^2 for x -> h(t-1) -> h -> y, checked once
against PyTorch autograd (error 1e-15). Predictive coding only matches it when the output error is a small
nudge on a small readout, so the readout is scaled down and the cosine between the two is the gate.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


D_IN, D_H, D_OUT, LR = 5, 8, 4, 1e-3


def run(T, B):
    spec = cases.streaming_spec(D_IN, D_H, D_OUT, lr=LR, ir=0.1)
    rng = np.random.default_rng(0)
    P = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}
    P["Wo"] *= 0.1
    model = dy.GraphModel(spec, B)
    for k, v in P.items():
        model.set_param(k, v.ravel())
    h_prev = np.zeros((B, D_H), np.float32)
    worst = {k: 1.0 for k in ("Wx", "U", "Wo", "bh", "bo")}
    for t in range(25):
        x = rng.normal(size=(B, D_IN)).astype(np.float32)
        h = np.tanh(x @ P["Wx"].T + h_prev @ P["U"].T + P["bh"])
        out = h @ P["Wo"].T + P["bo"]
        y = (out + 0.02 * rng.normal(size=out.shape)).astype(np.float32)
        d_out = y - out
        d_h = (d_out @ P["Wo"]) * (1 - h * h)
        grad = {"Wo": d_out.T @ h, "bo": d_out.sum(0), "Wx": d_h.T @ x, "U": d_h.T @ h_prev, "bh": d_h.sum(0)}
        before = {k: model.get_param(k).copy() for k in grad}
        model.train_step(x, y, T)
        for k, g in grad.items():
            if k == "U" and t == 0:
                continue
            step = (model.get_param(k) - before[k]) / LR
            worst[k] = min(worst[k], float(step @ g.ravel() / (np.linalg.norm(step) * np.linalg.norm(g) + 1e-12)))
        h_prev = h
        P = {k: model.get_param(k).reshape(v.shape) for k, v in P.items()}
    return worst


for T, B in ((20, 1), (100, 1), (50, 1)):
    worst = run(T, B)
    check(f"streaming, T={T}: every update points along the truncated gradient (worst cosine "
          f"{min(worst.values()):.4f})", min(worst.values()) > 0.99)

sys.exit(1 if fails else 0)
