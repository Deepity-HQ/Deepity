"""The C++ GraphModel against the C++ FullPCN, one phase at a time (docs/design/graph-runtime.md, phase 1)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


ACT = {"tanh": dp.TanH, "relu": dp.ReLU, "linear": None}


def predict_case(name, sizes, acts, B):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(dp.Linear(sizes[i], sizes[i + 1]))
        if ACT[acts[i]] is not None:
            layers.append(ACT[acts[i]]())
    net = dp.FullPCN(*layers, batch_size=B)
    net.configure(seed=5)
    model = dy.GraphModel(cases.fullpcn_spec(sizes, acts, feedback="off"), B)
    for i in range(len(sizes) - 1):
        model.set_param(f"W{i}", np.ascontiguousarray(net.layers[i].weights, dtype=np.float32))
        model.set_param(f"b{i}", np.ascontiguousarray(net.layers[i].biases, dtype=np.float32))
    x = np.random.default_rng(1).normal(size=(B, sizes[0])).astype(np.float32)
    want = np.array(net.predict(x if B > 1 else x[0])).reshape(B, -1)
    got = model.predict(x, sizes[-1])
    diff = float(np.abs(want - got).max())
    check(f"predict, {name} (max diff {diff:.1e})", diff < 1e-6)


predict_case("2 layers, batch 1", [6, 3], ["linear"], 1)
predict_case("tanh hidden, batch 1", [6, 8, 3], ["tanh", "linear"], 1)
predict_case("3 layers, batch 4", [6, 8, 8, 3], ["tanh", "relu", "linear"], 4)

model = dy.GraphModel(cases.fullpcn_spec([3, 2], ["linear"], feedback="off"), 1)
w = np.arange(6, dtype=np.float32)
model.set_param("W0", w)
check("set_param then get_param round-trips", np.array_equal(model.get_param("W0"), w))
try:
    model.set_param("W0", np.zeros(5, dtype=np.float32))
    check("a wrong-sized set_param is refused", False)
except (ValueError, RuntimeError):
    check("a wrong-sized set_param is refused", True)



def train_case(name, sizes, acts, B=1, T=1, steps=15, loss="mse", opt="SGD", decay=1e-3, tol=2e-5, fl=0.0,
               fto=False, psi_opt="SGD"):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(dp.Linear(sizes[i], sizes[i + 1]))
        if ACT[acts[i]] is not None:
            layers.append(ACT[acts[i]]())
    net = dp.FullPCN(*layers, batch_size=B)
    net.configure(seed=5, learning_rate=1e-2, inference_rate=0.1, feedback_rate=fl, lmbda=decay,
                  optimizer=opt, psi_optimizer=psi_opt, feedback_through_optimizer=fto,
                  use_cross_entropy=(loss == "ce"))
    spec = cases.fullpcn_spec(sizes, acts, loss=loss, feedback=("sum" if fto else "sgd") if fl or fto else "off",
                              opt=opt.lower(), psi_opt=psi_opt.lower(), fl=fl, decay=decay)
    model = dy.GraphModel(spec, B)
    n = len(sizes) - 1
    for i in range(n):
        model.set_param(f"W{i}", np.ascontiguousarray(net.layers[i].weights, dtype=np.float32))
        model.set_param(f"b{i}", np.ascontiguousarray(net.layers[i].biases, dtype=np.float32))
        if np.size(net.layers[i].psi) == model.param_size(f"Psi{i}"):
            model.set_param(f"Psi{i}", np.array(net.layers[i].psi, dtype=np.float32))
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, sizes[0])).astype(np.float32)
        t = rng.integers(0, sizes[-1], B)
        y = np.eye(sizes[-1], dtype=np.float32)[t] if loss == "ce" else rng.normal(size=(B, sizes[-1])).astype(np.float32)
        net.train_step(x if B > 1 else x[0], y if B > 1 else y[0], inference_steps=T)
        model.train_step(x, y, T)
    worst = 0.0
    for i in range(n):
        worst = max(worst, float(np.abs(np.array(net.layers[i].weights).ravel() - model.get_param(f"W{i}")).max()))
        worst = max(worst, float(np.abs(np.array(net.layers[i].biases).ravel() - model.get_param(f"b{i}")).max()))
        if np.size(net.layers[i].psi) == model.param_size(f"Psi{i}"):
            worst = max(worst, float(np.abs(np.array(net.layers[i].psi).ravel() - model.get_param(f"Psi{i}")).max()))
    check(f"train, {name}: weights after {steps} steps (max diff {worst:.1e})", worst < tol)


train_case("SGD, 1 layer, T=0", [6, 3], ["linear"], T=0)
train_case("SGD, 2 layers, T=1", [6, 8, 3], ["tanh", "linear"])
train_case("SGD, 3 layers, T=3", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=3)
train_case("SGD, batch of 4", [6, 8, 3], ["tanh", "linear"], B=4, T=2)
train_case("SGD, relu", [6, 8, 8, 3], ["relu", "relu", "linear"], T=2)
train_case("SGD, cross-entropy", [6, 8, 3], ["tanh", "linear"], loss="ce", T=2)
train_case("Adam", [6, 8, 8, 3], ["tanh", "tanh", "linear"], opt="ADAM", T=2)
train_case("AdamW", [6, 8, 8, 3], ["tanh", "tanh", "linear"], opt="ADAMW", T=2)

train_case("direct feedback, SGD", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=2, fl=1e-2)
train_case("direct feedback, T=0", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=0, fl=1e-2)
train_case("direct feedback, batch of 4, AdamW", [6, 8, 8, 3], ["tanh", "tanh", "linear"], B=4, T=2, fl=1e-2, opt="ADAMW")
train_case("direct feedback, Adam Psi", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=2, fl=1e-3, opt="ADAMW", psi_opt="ADAM")
train_case("direct feedback, cross-entropy", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=2, fl=1e-2, loss="ce")
train_case("feedback through the optimizer, AdamW", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=2, fl=1e-2, opt="ADAMW", fto=True, loss="ce")
train_case("feedback through the optimizer, SGD", [6, 8, 8, 3], ["tanh", "tanh", "linear"], T=0, fl=1e-2, fto=True)

report = dy.GraphModel(cases.fullpcn_spec([6, 8, 3], ["tanh", "linear"], feedback="off"), 1).report()
want = {"project": 2 * (6 * 8 + 8 * 3), "settle (one step)": 2 * (8 * 3) + 2 * (3 * 8),
        "update": 2 * (8 * 3) + 2 * (8 * 6 + 3 * 8) + 2 * (6 * 3 + 8 * 3)}
for phase, flops in want.items():
    check(f"report: {phase} flops equal a hand count ({flops})", report["phases"][phase]["flops"] == flops)
check("report: lifetimes share temporary space",
      0 < report["temp_bytes"] < report["temp_bytes_unshared"])

sys.exit(1 if fails else 0)
