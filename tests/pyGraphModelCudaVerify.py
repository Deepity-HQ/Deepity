"""GraphModel on the GPU against the same GraphModel on the CPU. Skips when there is no CUDA build.

Run with --time to also print the step time on each device.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


try:
    dy.GraphModel(cases.fullpcn_spec([4, 2], ["linear"], feedback="off"), 1, "cuda")
except (RuntimeError, ValueError) as err:
    print(f"SKIPPED: no CUDA available ({err})")
    sys.exit(0)

TOL = 2e-3


def data(spec, B, rng):
    d_in, d_out = spec["states"][0]["width"], spec["states"][-1]["width"]
    x = rng.normal(size=(B, d_in)).astype(np.float32)
    y = rng.normal(size=(B, d_out)).astype(np.float32)
    if spec["states"][-1].get("loss") == "ce":
        y = np.eye(d_out, dtype=np.float32)[rng.integers(0, d_out, B)]
    return x, y


def compare(name, spec, B, T, steps=15):
    for capture in ("0", "1"):
        os.environ["DEEPITY_GRAPH_CAPTURE"] = capture
        label = name + (" (graph capture)" if capture == "1" else " (eager launches)")
        try:
            compare_once(label, spec, B, T, steps)
        except RuntimeError as err:
            check(f"{label}: {str(err)[:140]}", False)
            return


def compare_once(name, spec, B, T, steps):
    rng = np.random.default_rng(3)
    init = {k: rng.normal(scale=0.3, size=v).astype(np.float32) for k, v in spec["params"].items()}
    models = [dy.GraphModel(spec, B, dev) for dev in ("cpu", "cuda")]
    for m in models:
        for k, v in init.items():
            m.set_param(k, v.ravel())
        m.seat()
    for _ in range(steps):
        x, y = data(spec, B, rng)
        for m in models:
            m.train_step(x, y, T)
    diff = max(float(np.abs(models[0].get_param(k) - models[1].get_param(k)).max()) for k in init)
    check(f"{name}: CPU and GPU weights after {steps} steps (max diff {diff:.1e})", diff < TOL)
    x, _ = data(spec, B, rng)
    out = spec["states"][-1]["width"]
    d = float(np.abs(models[0].predict(x, out) - models[1].predict(x, out)).max())
    check(f"{name}: predictions (max diff {d:.1e})", d < TOL)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
compare("SGD", cases.fullpcn_spec(S, A, feedback="off"), 4, 2)
compare("AdamW, cross-entropy", cases.fullpcn_spec(S, A, opt="adamw", loss="ce", feedback="off", lr=1e-3), 4, 2)
compare("direct feedback", cases.fullpcn_spec(S, A, fl=1e-2), 4, 2)
compare("feedback through the optimizer", cases.fullpcn_spec(S, A, opt="adamw", feedback="sum", fl=1e-2, lr=1e-3), 4, 2)
compare("iPC", cases.fullpcn_spec(S, A, ipc=True, feedback="off"), 4, 2)
compare("ePC", cases.fullpcn_spec(S, A, epc=True, feedback="off"), 4, 2)
compare("residual", cases.fullpcn_spec([6, 8, 8, 8, 3], ["tanh"] * 3 + ["linear"], residual=True, feedback="off"), 4, 2)
compare("DFP chain", cases.with_chain(cases.fullpcn_spec(S, A, fl=5e-2, lr=1e-2), rate="fl"), 4, 2)
compare("orthogonality job", cases.with_orthogonality(cases.fullpcn_spec(S, A, feedback="off"), every=2, rate=0.05), 4, 1)
compare("streaming with a carried state", cases.streaming_spec(3, 4, 2), 3, 2)
DIAMOND = [("x", 5, "linear"), ("a", 6, "tanh"), ("b", 6, "tanh"), ("c", 7, "tanh"), ("y", 3, "linear")]
compare("diamond graph", cases.graph_spec(DIAMOND, [("x", "a"), ("x", "b"), ("a", "c"), ("b", "c"), ("c", "y")], opt="adamw", lr=1e-3), 4, 2)

m = dy.GraphModel(cases.fullpcn_spec(S, A, feedback="off"), 4, "cuda")
m.set_scalar("lr", 0.0)
w0 = m.get_param("W0").copy()
rng = np.random.default_rng(0)
m.train_step(*data(cases.fullpcn_spec(S, A, feedback="off"), 4, rng), 2)
check("a rate set to zero freezes the weights on the GPU", np.array_equal(w0, m.get_param("W0")))
m.set_scalar("lr", 0.05)
m.train_step(*data(cases.fullpcn_spec(S, A, feedback="off"), 4, rng), 2)
check("a rate raised afterwards takes effect without a rebuild", not np.array_equal(w0, m.get_param("W0")))

if "--time" in sys.argv:
    spec = cases.fullpcn_spec([784, 512, 512, 10], ["tanh", "tanh", "linear"], opt="adamw", loss="ce", feedback="off", lr=1e-3)
    for B in (1, 250, 1000):
        for dev in ("cpu", "cuda"):
            m = dy.GraphModel(spec, B, dev)
            rng = np.random.default_rng(0)
            x, y = data(spec, B, rng)
            for _ in range(3):
                m.train_step(x, y, 2)
            t = time.perf_counter()
            for _ in range(20):
                m.train_step(x, y, 2)
            print(f"time: batch {B:5d} {dev:4s} {(time.perf_counter() - t) / 20 * 1e3:8.2f} ms per train step (T=2)")

sys.exit(1 if fails else 0)
