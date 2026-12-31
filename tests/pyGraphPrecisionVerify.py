"""Precision weighting in the graph runtime: the C++ model against the NumPy interpreter, both orders,
the refusals, and a trainable file that resumes with the learned precisions."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402
from rework.interp import Interpreter  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


SIZES, ACTS = [6, 8, 8, 3], ["tanh", "tanh", "linear"]


def init_params(spec, seed):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}


def pair(spec, B, seed=3):
    init = init_params(spec, seed)
    ref = Interpreter(spec, {k: v.copy() for k, v in init.items()})
    model = dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    return ref, model, init


def run_case(name, B, T, order, opt="sgd", steps=20, rate=5e-2, fl=0.0, act=ACTS):
    spec = cases.with_precision(
        cases.fullpcn_spec(SIZES, act, opt=opt, fl=fl, lr=1e-2 if opt == "sgd" else 1e-3), rate=rate, order=order)
    ref, model, init = pair(spec, B)
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, 6)).astype(np.float32)
        y = rng.normal(size=(B, 3)).astype(np.float32)
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    moved = max(float(np.abs(pr["p"] - 1).max()) for pr in ref.prec.values())
    check(f"{name} (max diff {diff:.1e}, precision moved {moved:.2f})", diff < 1e-5 and moved > 1e-3)


for order in ("after_weights", "before_weights"):
    run_case(f"SGD, T=2, batch 1, {order}", 1, 2, order)
    run_case(f"SGD, T=3, batch 4, {order}", 4, 3, order)
    run_case(f"SGD, T=0, batch 4, {order}", 4, 0, order)
    run_case(f"AdamW, T=2, batch 4, {order}", 4, 2, order, opt="adamw")
    run_case(f"relu hidden, T=2, batch 4, {order}", 4, 2, order, act=["relu", "relu", "linear"])
    run_case(f"with direct feedback, T=2, batch 4, {order}", 4, 2, order, fl=1e-2)

after = cases.with_precision(cases.fullpcn_spec(SIZES, ACTS, lr=1e-2), order="after_weights")
before = cases.with_precision(cases.fullpcn_spec(SIZES, ACTS, lr=1e-2), order="before_weights")
init = init_params(after, 3)
out = {}
for key, spec in (("after", after), ("before", before)):
    m = dy.GraphModel(spec, 4)
    for k, v in init.items():
        m.set_param(k, v.ravel())
    rng = np.random.default_rng(1)
    for _ in range(10):
        m.train_step(rng.normal(size=(4, 6)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32), 2)
    out[key] = m.get_param("W0")
check("the two orders are different updates", float(np.abs(out["after"] - out["before"]).max()) > 1e-6)

plain = cases.fullpcn_spec(SIZES, ACTS, lr=1e-2)
weighted = cases.with_precision(plain, rate=5e-2)
a, b = dy.GraphModel(plain, 4), dy.GraphModel(weighted, 4)
for k, v in init_params(plain, 3).items():
    a.set_param(k, v.ravel())
    b.set_param(k, v.ravel())
rng = np.random.default_rng(2)
for _ in range(10):
    x, y = rng.normal(size=(4, 6)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32)
    a.train_step(x, y, 2)
    b.train_step(x, y, 2)
check("precision changes what is learned", float(np.abs(a.get_param("W0") - b.get_param("W0")).max()) > 1e-6)

unit = cases.with_precision(plain, rate=0.0)
c = dy.GraphModel(unit, 4)
d = dy.GraphModel(plain, 4)
for k, v in init_params(plain, 3).items():
    c.set_param(k, v.ravel())
    d.set_param(k, v.ravel())
rng = np.random.default_rng(2)
for _ in range(10):
    x, y = rng.normal(size=(4, 6)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32)
    c.train_step(x, y, 2)
    d.train_step(x, y, 2)
same = max(float(np.abs(c.get_param(k) - d.get_param(k)).max()) for k in plain["params"])
check(f"a precision that never learns leaves the model as it was (max diff {same:.1e})", same < 1e-6)


def refused(name, spec, text):
    try:
        dy.GraphModel(spec, 1)
        check(f"{name} is refused", False)
    except (RuntimeError, ValueError) as err:
        check(f"{name} is refused with a message that says why", text in str(err))


def with_state(spec, index, **block):
    spec = cases.with_precision(spec)
    spec["states"][index]["precision"] = {"kind": "diagonal", "rate": "pr", **block}
    return spec


refused("a precision on the input", with_state(plain, 0), "input")
refused("an unknown kind", with_state(plain, 1, kind="full"), "precision kind")
refused("an unknown rate", with_state(plain, 1, rate="nope"), "scalar")
refused("an unknown order", with_state(plain, 1, order="sometime"), "order")
ce = cases.fullpcn_spec(SIZES, ACTS, loss="ce")
ce["states"][-1]["precision"] = {"kind": "diagonal", "rate": "fl", "order": "after_weights"}
refused("a precision on a cross-entropy error", ce, "cross-entropy")
ipc = cases.with_precision(cases.fullpcn_spec(SIZES, ACTS, ipc=True))
refused("a precision with iPC", ipc, "plain settle")



def legacy_case(opt, method, order, zero_start, expect_equal, steps=30, B=4, T=3):
    import deepity as dp

    net = dp.SequentialPCN(dp.Linear(6, 8), dp.TanH(), dp.Linear(8, 8), dp.TanH(), dp.Linear(8, 3), batch_size=B)
    net.configure(learning_rate=1e-2, inference_rate=0.1, precision_rate=5e-2, lmbda=1e-3, optimizer=opt.upper())
    spec = cases.discriminative_spec(SIZES, ACTS, order=order, opt=opt, zero_start=zero_start)
    model = dy.GraphModel(spec, B)
    for i in range(3):
        model.set_param(f"W{i}", np.ascontiguousarray(net.layers[i].weights, dtype=np.float32))
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, 6)).astype(np.float32)
        y = rng.normal(size=(B, 3)).astype(np.float32)
        getattr(net, method)(x.ravel(), y.ravel(), T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(np.array(net.layers[i].weights).ravel() - model.get_param(f"W{i}")).max()) for i in range(3))
    what = "matches" if expect_equal else "is not"
    check(f"SequentialPCN.{method}, {opt}: the graph with {order}, zero start {zero_start} {what} it (max diff {diff:.1e})",
          diff < 1e-5 if expect_equal else diff > 1e-5)


for opt in ("sgd", "adamw"):
    legacy_case(opt, "train_step_with_projection", "before_weights", False, True)
    legacy_case(opt, "train_step", "after_weights", True, True)
    legacy_case(opt, "train_step_with_projection", "after_weights", False, False)
    legacy_case(opt, "train_step", "before_weights", True, False)

with tempfile.TemporaryDirectory() as tmp:
    model = dy.GraphModel(weighted, 4)
    for k, v in init_params(plain, 3).items():
        model.set_param(k, v.ravel())
    rng = np.random.default_rng(5)
    for _ in range(8):
        model.train_step(rng.normal(size=(4, 6)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32), 2)
    path = os.path.join(tmp, "p.safetensors")
    model.save(path)
    loaded = dy.GraphModel.load(path, 4)
    for _ in range(8):
        x, y = rng.normal(size=(4, 6)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32)
        model.train_step(x, y, 2)
        loaded.train_step(x, y, 2)
    diff = max(float(np.abs(model.get_param(k) - loaded.get_param(k)).max()) for k in plain["params"])
    check(f"a trainable file resumes with the learned precisions (max diff {diff:.1e})", diff == 0.0)

sys.exit(1 if fails else 0)
