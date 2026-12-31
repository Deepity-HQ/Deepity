"""Trains FullPCN/DKPPCN and GraphModel side by side from the same weights on the same batches, and
reports test accuracy and weight drift over time: python rework/compare_learning.py [STEPS]."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
B, T, D, H, C = 32, 5, 20, 64, 5
ACT = {"tanh": dp.TanH, "relu": dp.ReLU, "linear": None}


def make_task(seed=0, n_train=4096, n_test=1024):
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=(D, 32)), rng.normal(size=(32, C))

    def draw(n):
        x = rng.normal(size=(n, D)).astype(np.float32)
        return x, np.argmax(np.tanh(x @ w1) @ w2, axis=1)

    return draw(n_train), draw(n_test)


def accuracy(predict, x, t):
    hits = 0
    for i in range(0, len(x), B):
        out = np.array(predict(x[i:i + B])).reshape(B, -1)
        hits += int((out.argmax(axis=1) == t[i:i + B]).sum())
    return hits / len(x)


def run(name, make_net, spec, data):
    (xtr, ttr), (xte, tte) = data
    net = make_net()
    model = dy.GraphModel(spec, B)
    for i in range(3):
        model.set_param(f"W{i}", np.ascontiguousarray(net.layers[i].weights, dtype=np.float32))
        model.set_param(f"b{i}", np.ascontiguousarray(net.layers[i].biases, dtype=np.float32))
        if np.size(net.layers[i].psi) == model.param_size(f"Psi{i}"):
            model.set_param(f"Psi{i}", np.array(net.layers[i].psi, dtype=np.float32))
    rng = np.random.default_rng(7)
    print(f"\n{name}")
    print(f"{'step':>6} {'old acc':>8} {'graph acc':>10} {'agree':>7} {'max |dW|':>10}")
    for step in range(STEPS + 1):
        if step % max(STEPS // 8, 1) == 0:
            a_old = accuracy(net.predict, xte, tte)
            a_new = accuracy(lambda x: model.predict(x, C), xte, tte)
            agree = np.mean([
                (np.array(net.predict(xte[i:i + B])).reshape(B, -1).argmax(1) ==
                 model.predict(xte[i:i + B], C).reshape(B, -1).argmax(1)).mean()
                for i in range(0, len(xte), B)])
            drift = max(float(np.abs(np.array(net.layers[i].weights).ravel() - model.get_param(f"W{i}")).max())
                        for i in range(3))
            print(f"{step:>6} {a_old:>8.3f} {a_new:>10.3f} {agree:>7.3f} {drift:>10.2e}")
        if step == STEPS:
            break
        idx = rng.integers(0, len(xtr), B)
        x, t = xtr[idx], ttr[idx]
        y = np.eye(C, dtype=np.float32)[t]
        net.train_step(x, y, inference_steps=T)
        model.train_step(x, y, T)


def fullpcn(opt, ce, fl, ir, lr, decay=1e-3):
    def make():
        layers = []
        for a, b, act in [(D, H, "tanh"), (H, H, "tanh"), (H, C, "linear")]:
            layers.append(dp.Linear(a, b))
            if ACT[act] is not None:
                layers.append(ACT[act]())
        net = dp.FullPCN(*layers, batch_size=B)
        net.configure(seed=5, learning_rate=lr, inference_rate=ir, feedback_rate=fl, lmbda=decay, optimizer=opt,
                      use_cross_entropy=ce)
        return net

    spec = cases.fullpcn_spec([D, H, H, C], ["tanh", "tanh", "linear"], loss="ce" if ce else "mse",
                              feedback="sgd" if fl else "off", opt=opt.lower(), lr=lr, ir=ir, fl=fl, decay=decay)
    return make, spec


def dkppcn(lr, ir, fl, decay=1e-3):
    def make():
        net = dp.DKPPCN(dp.Linear(D, H), dp.TanH(), dp.Linear(H, H), dp.TanH(), dp.Linear(H, C), batch_size=B)
        net.configure(learning_rate=lr, inference_rate=ir, feedback_rate=fl, lmbda=decay, optimizer="SGD",
                      psi_rule="kp")
        net.randomize_weights(3)
        return net

    spec = cases.fullpcn_spec([D, H, H, C], ["tanh", "tanh", "linear"], opt="sgd", lr=lr, ir=ir, fl=fl, decay=decay)
    spec["compat"] |= {"feedback_before_settle": True}
    for r in spec["rules"]:
        for term in r.get("error", []):
            term.pop("decay", None)
        if r["kind"] == "psi":
            r["opt"].pop("decay", None)
    return make, spec


if __name__ == "__main__":
    data = make_task()
    for name, (make, spec) in [
        ("FullPCN, SGD, cross-entropy, direct feedback", fullpcn("SGD", True, 1e-2, 0.1, 5e-2)),
        ("FullPCN, AdamW, cross-entropy, no feedback, ir 0.1", fullpcn("ADAMW", True, 0.0, 0.1, 2e-3)),
        ("FullPCN, AdamW, cross-entropy, no feedback, ir 0.05", fullpcn("ADAMW", True, 0.0, 0.05, 2e-3)),
        ("DKPPCN, kp, SGD, mean-squared error", dkppcn(5e-2, 0.1, 5e-2)),
    ]:
        run(name, make, spec, data)
