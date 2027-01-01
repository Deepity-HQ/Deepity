"""The C++ GraphModel against the NumPy interpreter, one phase at a time (docs/design/graph-runtime.md, phase 1)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402
from rework.interp import Interpreter  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


ACT = {"tanh": dp.TanH, "relu": dp.ReLU, "linear": None}


model = dy.GraphModel(cases.fullpcn_spec([3, 2], ["linear"], feedback="off"), 1)
w = np.arange(6, dtype=np.float32)
model.set_param("W0", w)
check("set_param then get_param round-trips", np.array_equal(model.get_param("W0"), w))
try:
    model.set_param("W0", np.zeros(5, dtype=np.float32))
    check("a wrong-sized set_param is refused", False)
except (ValueError, RuntimeError):
    check("a wrong-sized set_param is refused", True)


H3, A3 = [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"]


def chain_case(name, B, T, opt, steps=20, loss="mse"):
    sizes, acts = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
    spec = cases.with_chain(cases.fullpcn_spec(sizes, acts, loss=loss, opt=opt, fl=5e-2, lr=1e-3), rate="chain")
    spec["scalars"]["chain"] = 0.3
    rng = np.random.default_rng(3)
    init = {k: rng.normal(scale=0.3, size=v).astype(np.float32) for k, v in spec["params"].items()}
    ref, model = Interpreter(spec, {k: v.copy() for k, v in init.items()}), dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    ref.seat_chain()
    model.seat()
    for _ in range(steps):
        x = rng.normal(size=(B, 6)).astype(np.float32)
        y = rng.normal(size=(B, 3)).astype(np.float32)
        if loss == "ce":
            y = np.eye(3, dtype=np.float32)[rng.integers(0, 3, B)]
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"DFP chain, {name} (max diff {diff:.1e})", diff < 1e-5)


chain_case("SGD, T=2", 1, 2, "sgd")
chain_case("AdamW, batch of 4, T=1", 4, 1, "adamw")
chain_case("SGD, T=0", 1, 0, "sgd")


def shared_case(B, T):
    sizes, acts = [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"]
    spec = cases.with_shared_feedback(cases.fullpcn_spec(sizes, acts, fl=1e-2, lr=1e-2))
    rng = np.random.default_rng(4)
    init = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}
    ref, model = Interpreter(spec, {k: v.copy() for k, v in init.items()}), dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    for _ in range(15):
        x = rng.normal(size=(B, 6)).astype(np.float32)
        y = rng.normal(size=(B, 3)).astype(np.float32)
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"shared feedback, batch {B}, T={T} (max diff {diff:.1e})", diff < 1e-5)
    check("shared feedback: aliased Psi stores one copy", model.get_param("Psi1").tolist() == model.get_param("Psi3").tolist())


shared_case(1, 2)
shared_case(4, 1)


def orth_case(name, sizes, acts, every, B=2, steps=12):
    spec = cases.with_orthogonality(cases.fullpcn_spec(sizes, acts, lr=1e-2), every=every, rate=0.05)
    rng = np.random.default_rng(6)
    init = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}
    ref, model = Interpreter(spec, {k: v.copy() for k, v in init.items()}), dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    for _ in range(steps):
        x = rng.normal(size=(B, sizes[0])).astype(np.float32)
        y = rng.normal(size=(B, sizes[-1])).astype(np.float32)
        ref.train_step(x, y, steps=1)
        model.train_step(x, y, 1)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"orthogonality, {name} (max diff {diff:.1e})", diff < 1e-5)
    w = model.get_param("W0").reshape(spec["params"]["W0"])
    gram = w.T @ w if w.shape[0] >= w.shape[1] else w @ w.T
    check(f"orthogonality, {name}: the job really ran", float(np.abs(gram - np.eye(len(gram))).max()) < float(
        np.abs((lambda a: a.T @ a if a.shape[0] >= a.shape[1] else a @ a.T)(init["W0"].reshape(w.shape)) - np.eye(len(gram))).max()))


orth_case("wide and tall weights, every 3", [6, 10, 4, 3], ["tanh", "tanh", "linear"], 3)
orth_case("every step", [6, 5, 3], ["tanh", "linear"], 1)


def stream_case(name, B, T, opt="sgd", steps=12):
    spec = cases.streaming_spec(3, 4, 2, lr=1e-2)
    if opt != "sgd":
        for r in spec["rules"]:
            r["opt"] = {"kind": opt, "lr": "lr", "decay": "decay"}
        spec["scalars"]["decay"] = 1e-3
    rng = np.random.default_rng(8)
    init = {k: rng.normal(scale=0.5, size=v).astype(np.float32) for k, v in spec["params"].items()}
    ref, model = Interpreter(spec, {k: v.copy() for k, v in init.items()}), dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    worst = 0.0
    for _ in range(4):
        x = rng.normal(size=(B, 3)).astype(np.float32)
        worst = max(worst, float(np.abs(ref.predict(x, advance=True) - model.predict(x, 2, advance=True)).max()))
    ref.reset_stream()
    model.reset_stream()
    for _ in range(steps):
        x = rng.normal(size=(B, 3)).astype(np.float32)
        y = rng.normal(size=(B, 2)).astype(np.float32)
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"streaming, {name}: predictions with a carried state (max diff {worst:.1e})", worst < 1e-5)
    check(f"streaming, {name}: weights after {steps} steps (max diff {diff:.1e})", diff < 1e-5)


stream_case("SGD, batch 1, T=3", 1, 3)
stream_case("AdamW, batch of 3 streams, T=2", 3, 2, opt="adamw")
stream_case("SGD, T=0", 2, 0)


def graph_case(name, spec, B, T, steps=15):
    rng = np.random.default_rng(11)
    init = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}
    ref, model = Interpreter(spec, {k: v.copy() for k, v in init.items()}), dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    d_in, d_out = spec["states"][0]["width"], spec["states"][-1]["width"]
    for _ in range(steps):
        x = rng.normal(size=(B, d_in)).astype(np.float32)
        y = rng.normal(size=(B, d_out)).astype(np.float32)
        if spec["states"][-1].get("loss") == "ce":
            y = np.eye(d_out, dtype=np.float32)[rng.integers(0, d_out, B)]
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"graph, {name}: weights after {steps} steps (max diff {diff:.1e})", diff < 2e-5)
    x = rng.normal(size=(B, d_in)).astype(np.float32)
    d = float(np.abs(ref.predict(x) - model.predict(x, d_out)).max())
    check(f"graph, {name}: prediction (max diff {d:.1e})", d < 1e-5)


TWO = [("x", 5, "linear"), ("a", 6, "tanh"), ("b", 4, "relu"), ("y", 3, "linear")]
graph_case("two branches joining at the terminal", cases.graph_spec(TWO, [("x", "a"), ("x", "b"), ("a", "y"), ("b", "y")]), 1, 2)
DIAMOND = [("x", 5, "linear"), ("a", 6, "tanh"), ("b", 6, "tanh"), ("c", 7, "tanh"), ("y", 3, "linear")]
D_EDGES = [("x", "a"), ("x", "b"), ("a", "c"), ("b", "c"), ("c", "y")]
graph_case("diamond, hidden join", cases.graph_spec(DIAMOND, D_EDGES), 4, 3, steps=12)
graph_case("diamond, AdamW, cross-entropy", cases.graph_spec(DIAMOND, D_EDGES, opt="adamw", loss="ce"), 3, 2)
graph_case("diamond, T=0", cases.graph_spec(DIAMOND, D_EDGES), 2, 0)
NARROW = [("x", 5, "linear"), ("a", 6, "tanh"), ("y", 1, "linear")]
graph_case("one-wide terminal, batch 1", cases.graph_spec(NARROW, [("x", "a"), ("a", "y")]), 1, 2)
graph_case("one-wide terminal, batch 3", cases.graph_spec(NARROW, [("x", "a"), ("a", "y")]), 3, 2)
SIG = [("x", 5, "linear"), ("a", 6, "sigmoid"), ("y", 3, "linear")]
graph_case("sigmoid hidden state", cases.graph_spec(SIG, [("x", "a"), ("a", "y")]), 4, 3)
graph_case("diamond, iPC", cases.graph_spec(DIAMOND, D_EDGES, ipc=True), 2, 2)
graph_case("diamond, direct feedback", cases.graph_spec(DIAMOND, D_EDGES, feedback=True), 2, 2)
SKIP = [("x", 5, "linear"), ("h1", 6, "tanh"), ("h2", 6, "tanh"), ("y", 3, "linear")]
graph_case("a skip from h1 straight to the output", cases.graph_spec(SKIP, [("x", "h1"), ("h1", "h2"), ("h2", "y"), ("h1", "y")]), 2, 2)
graph_case("a residual skip inside a branch", cases.graph_spec(SKIP, [("x", "h1"), ("h1", "h2", "residual"), ("h2", "y"), ("h1", "y")], feedback=True), 2, 3)
graph_case("a hidden state read by two later states", cases.graph_spec(DIAMOND, [("x", "a"), ("a", "b"), ("a", "c"), ("b", "c"), ("c", "y")]), 2, 2)


def refused(name, spec, text):
    try:
        dy.GraphModel(spec, 1)
        check(f"graph: {name} is refused", False)
    except (RuntimeError, ValueError) as err:
        check(f"graph: {name} is refused with a message that says why", text in str(err))


cyc = cases.graph_spec(DIAMOND, D_EDGES + [("c", "a")])
refused("a cycle", cyc, "cycle")
lonely = cases.graph_spec(DIAMOND, [("x", "a"), ("a", "c"), ("c", "y")])
refused("a hidden state nothing predicts", lonely, "nothing predicting")
refused("an edge out of the terminal", cases.graph_spec(DIAMOND, D_EDGES + [("y", "c")]), "from the input or a hidden state")
refused("an edge into the input", cases.graph_spec(DIAMOND, D_EDGES + [("a", "x")]), "into a hidden or terminal")

report = dy.GraphModel(cases.fullpcn_spec([6, 8, 3], ["tanh", "linear"], feedback="off"), 1).report()
want = {"project": 2 * (6 * 8 + 8 * 3), "settle (one step)": 2 * (8 * 3) + 2 * (3 * 8),
        "update": 2 * (8 * 3) + 2 * (8 * 6 + 3 * 8) + 2 * (6 * 3 + 8 * 3)}
for phase, flops in want.items():
    check(f"report: {phase} flops equal a hand count ({flops})", report["phases"][phase]["flops"] == flops)
check("report: lifetimes share temporary space",
      0 < report["temp_bytes"] < report["temp_bytes_unshared"])

sys.exit(1 if fails else 0)
