"""Convolution edges in the graph runtime: the C++ model against the NumPy interpreter, against the library's
SimpleConvolutionalPCN, the refusals, and a trainable file that resumes."""
import os
import sys
import tempfile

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


def init_params(spec, seed):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in spec["params"].items()}


def widths(spec):
    return spec["states"][0]["width"], spec["states"][-1]["width"]


def run_case(name, spec, B, T, steps=15):
    init = init_params(spec, 3)
    ref = Interpreter(spec, {k: v.copy() for k, v in init.items()})
    model = dy.GraphModel(spec, B)
    for k, v in init.items():
        model.set_param(k, v.ravel())
    nx, ny = widths(spec)
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, nx)).astype(np.float32)
        y = rng.normal(size=(B, ny)).astype(np.float32)
        ref.train_step(x, y, steps=T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(ref.p[k].ravel() - model.get_param(k).ravel()).max()) for k in init)
    check(f"{name} (max diff {diff:.1e})", diff < 2e-5)


SHAPE = (2, 6, 6)
TWO = [(4, 3, 1, 1, "tanh"), (3, 3, 2, 1, "linear")]
for opt in ("sgd", "adamw"):
    lr = 1e-2 if opt == "sgd" else 1e-3
    kw = dict(stale_update=False, opt=opt, lr=lr)
    run_case(f"two convolutions, {opt}, T=3, batch 4", cases.conv_spec(SHAPE, TWO, **kw), 4, 3)
    run_case(f"two convolutions, {opt}, T=2, batch 1", cases.conv_spec(SHAPE, TWO, **kw), 1, 2)
    run_case(f"two convolutions, {opt}, T=0, batch 4", cases.conv_spec(SHAPE, TWO, **kw), 4, 0)
run_case("a stride of 2 without padding",
         cases.conv_spec((3, 7, 7), [(5, 3, 2, 0, "relu"), (2, 2, 1, 0, "linear")], stale_update=False), 3, 2)
run_case("convolutions into a dense head",
         cases.conv_spec(SHAPE, [(4, 3, 1, 1, "tanh"), (4, 3, 2, 1, "tanh")], head=(5, "linear"), stale_update=False), 4, 3)
run_case("a residual convolution",
         cases.conv_spec(SHAPE, [(4, 3, 1, 1, "tanh"), (4, 3, 1, 1, "tanh"), (3, 3, 1, 1, "linear")], residual=True, stale_update=False), 4, 3)
run_case("a cross-entropy head",
         cases.conv_spec(SHAPE, [(4, 3, 1, 1, "relu")], head=(5, "linear"), loss="ce", stale_update=False), 4, 2)
POOLED = [(4, 3, 1, 1, "tanh", 2), (3, 3, 1, 1, "linear")]
for opt in ("sgd", "adamw"):
    run_case(f"max pooling after a convolution, {opt}", cases.conv_spec(SHAPE, POOLED, opt=opt, lr=1e-2 if opt == "sgd" else 1e-3, stale_update=False), 4, 3)
run_case("max pooling with relu into a dense head",
         cases.conv_spec(SHAPE, [(4, 3, 1, 1, "relu", 2), (4, 3, 1, 1, "relu", 3)], head=(5, "linear"), stale_update=False), 3, 2)
run_case("max pooling at batch 1", cases.conv_spec(SHAPE, POOLED, stale_update=False), 1, 2)
run_case("iPC", {**cases.conv_spec(SHAPE, TWO, stale_update=False), "settle": {"ipc": True, "epc": False}}, 4, 2)


def legacy_case(opt, method, zero_start, B=4, T=3, steps=20):
    net = dp.SimpleConvolutionalPCN(dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.TanH(), dp.Convolution(3, 3, 3, 2, 2, 1, 1),
                                    input_shape=SHAPE, batch_size=B)
    net.configure(learning_rate=1e-2, inference_rate=0.1, lmbda=1e-3, optimizer=opt.upper())
    model = dy.GraphModel(cases.conv_spec(SHAPE, TWO, opt=opt, zero_start=zero_start), B)
    init = np.random.default_rng(7)
    for i in range(2):
        w = init.normal(scale=0.4, size=np.array(net.layers[i].weights).shape).astype(np.float32)
        b = init.normal(scale=0.1, size=np.array(net.layers[i].biases).shape).astype(np.float32)
        net.layers[i].set_weights(w)
        net.layers[i].set_biases(b)
        model.set_param(f"W{i}", w.ravel())
        model.set_param(f"b{i}", b)
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, 72)).astype(np.float32)
        y = rng.normal(size=(B, 27)).astype(np.float32)
        getattr(net, method)(x.ravel(), y.ravel(), T)
        model.train_step(x, y, T)
    diff = max(float(np.abs(np.array(net.layers[i].weights).ravel() - model.get_param(f"W{i}")).max()) for i in range(2))
    check(f"SimpleConvolutionalPCN.{method}, {opt}: the graph matches it (max diff {diff:.1e})", diff < (1e-4 if opt == "adamw" else 1e-5))


for opt in ("sgd", "adamw"):
    legacy_case(opt, "train_step", True)
    legacy_case(opt, "train_step_with_projection", False)


def refused(name, spec, text):
    try:
        dy.GraphModel(spec, 2)
        check(f"{name} is refused", False)
    except (RuntimeError, ValueError) as err:
        check(f"{name} is refused with a message that says why", text in str(err))


base = cases.conv_spec(SHAPE, TWO)
bad = cases.conv_spec(SHAPE, TWO)
bad["states"][1]["width"] += 1
refused("a state width that is not the convolution's output", bad, "do not match")
bad = cases.conv_spec(SHAPE, TWO)
bad["params"]["W0"] = [4, 2, 3, 2]
refused("a weight of the wrong size", bad, "wrongly sized")
bad = cases.conv_spec(SHAPE, TWO)
bad["edges"][0]["conv"]["k_h"] = 9
refused("a kernel larger than the padded input", bad, "no output")
bad = cases.conv_spec(SHAPE, TWO)
bad["settle"] = {"ipc": False, "epc": True}
refused("ePC", bad, "ePC")
bad = cases.conv_spec(SHAPE, TWO)
bad["rules"][0]["error"].append({"kind": "feedback", "via": "Psi", "source": "y", "apply": "sgd", "lr": "fl", "decay": "decay"})
bad["params"]["Psi"] = [4 * 6 * 6, 27]
refused("a feedback error on a convolution edge", bad, "local error only")

bad = cases.conv_spec(SHAPE, POOLED)
bad["states"][1]["width"] += 1
refused("a pooled state of the wrong width", bad, "do not match")
bad = cases.conv_spec(SHAPE, POOLED)
bad["states"][1]["pool"]["k_h"] = 9
refused("a pooling window larger than the map", bad, "no output")
bad = cases.conv_spec(SHAPE, [(4, 3, 1, 1, "tanh")], head=(5, "linear"))
bad["states"][-1]["pool"] = {"k_h": 1, "k_w": 1}
refused("pooling a state that a dense edge predicts", bad, "convolution")

with tempfile.TemporaryDirectory() as tmp:
    spec = cases.conv_spec(SHAPE, POOLED, opt="adamw", lr=1e-3)
    model = dy.GraphModel(spec, 4)
    for k, v in init_params(spec, 3).items():
        model.set_param(k, v.ravel())
    rng = np.random.default_rng(5)
    for _ in range(6):
        model.train_step(rng.normal(size=(4, 72)).astype(np.float32), rng.normal(size=(4, 3 * 3 * 3)).astype(np.float32), 2)
    path = os.path.join(tmp, "c.safetensors")
    model.save(path)
    loaded = dy.GraphModel.load(path, 4)
    for _ in range(6):
        x, y = rng.normal(size=(4, 72)).astype(np.float32), rng.normal(size=(4, 3 * 3 * 3)).astype(np.float32)
        model.train_step(x, y, 2)
        loaded.train_step(x, y, 2)
    diff = max(float(np.abs(model.get_param(k) - loaded.get_param(k)).max()) for k in spec["params"])
    check(f"a trainable file with convolution edges resumes exactly (max diff {diff:.1e})", diff == 0.0)

sys.exit(1 if fails else 0)
