"""GraphModel on the GPU against the same GraphModel on the CPU. Skips when there is no CUDA build.

Run with --time to also print the step time on each device.
"""
import os
import sys
import time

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
    trace = []
    for _ in range(steps):
        x, y = data(spec, B, rng)
        for m in models:
            m.train_step(x, y, T)
        trace.append(max(float(np.abs(models[0].get_param(k) - models[1].get_param(k)).max()) for k in init))
    per = {k: float(np.abs(models[0].get_param(k) - models[1].get_param(k)).max()) for k in init}
    diff = max(per.values())
    worst = ", ".join(f"{k} {v:.1e}" for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:3])
    check(f"{name}: CPU and GPU weights after {steps} steps (max diff {diff:.1e}, worst {worst})" + ("" if diff < TOL else f", per step {' '.join(f'{t:.0e}' for t in trace)}"), diff < TOL)
    x, _ = data(spec, B, rng)
    out = spec["states"][-1]["width"]
    d = float(np.abs(models[0].predict(x, out) - models[1].predict(x, out)).max())
    check(f"{name}: predictions (max diff {d:.1e})", d < TOL)
    if spec.get("energy"):
        e = [m.energy() for m in models]
        check(f"{name}: CPU and GPU energy ({e[0]:.4f} vs {e[1]:.4f})", abs(e[0] - e[1]) < 1e-3 * max(1.0, abs(e[0])))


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
compare("precision weighting, updated after the weights", cases.with_precision(cases.fullpcn_spec(S, A, feedback="off"), rate=5e-2), 4, 2)
compare("precision weighting, updated before the weights, AdamW",
        cases.with_precision(cases.fullpcn_spec(S, A, opt="adamw", feedback="off", lr=1e-3), rate=5e-2, order="before_weights"), 4, 2)
compare("precision-weighted network of the C++ library", cases.discriminative_spec(S, A, order="after_weights", zero_start=True), 4, 3)
compare("convolutions", cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "tanh"), (3, 3, 2, 1, "linear")], opt="adamw", lr=1e-3, stale_update=False), 4, 2)
compare("convolutions into a dense head with cross-entropy",
        cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "relu"), (4, 3, 2, 1, "tanh")], head=(5, "linear"), loss="ce", stale_update=False), 4, 2)
compare("a residual convolution", cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "tanh"), (4, 3, 1, 1, "tanh"), (3, 3, 1, 1, "linear")], residual=True, stale_update=False), 4, 2)
compare("max pooling", cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "tanh", 2), (3, 3, 1, 1, "linear")], opt="adamw", lr=1e-3, stale_update=False), 4, 2)
compare("max pooling with relu into a dense head",
        cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "relu", 2), (4, 3, 1, 1, "relu", 3)], head=(5, "linear"), stale_update=False), 3, 2)
def objects(mu_pc=False, momentum=None, center=False, optimizer=None):
    g = dp.Graph(inference_rate=0.1)
    states = [g.input(6), g.hidden(8, "tanh"), g.hidden(8, "tanh"), g.output(3)]
    for a, b in zip(states, states[1:]):
        g.connect(a, b)
    if mu_pc:
        g.mu_pc()
    if momentum:
        g.momentum(momentum)
    if center:
        g.center_weights()
    g.feedback(states[-1], rate=1e-2)
    return g.to_spec(optimizer or dp.SGD(lr=1e-2, decay=1e-3))


compare("muPC scaling", objects(mu_pc=True), 4, 2)
compare("muPC scaling, AdamW", objects(mu_pc=True, optimizer=dp.AdamW(lr=1e-3, decay=1e-3)), 4, 2)
compare("momentum settling", objects(momentum=0.8), 4, 3)
compare("weight centering", objects(center=True), 4, 2)
def belief_activation(optimizer):
    g = dp.Graph(inference_rate=0.1)
    states = [g.input(6), g.hidden(8, "tanh", belief_act=True), g.hidden(8, "relu", belief_act=True), g.output(3)]
    for a, b in zip(states, states[1:]):
        g.connect(a, b)
    g.start_from_zero()
    g.update_from_last_step()
    return g.to_spec(optimizer)


compare("belief activation (SimplePCN)", belief_activation(dp.SGD(lr=1e-2, decay=1e-3)), 4, 3)
compare("belief activation, AdamW", belief_activation(dp.AdamW(lr=1e-3, decay=1e-3)), 4, 3)
def dkp(optimizer, rule, psi_decay):
    g = dp.Graph(inference_rate=0.1)
    states = [g.input(6), g.hidden(8, "tanh"), g.hidden(8, "tanh"), g.output(3)]
    for a, b in zip(states, states[1:]):
        g.connect(a, b)
    g.feedback(states[-1], rate=1e-2, target=rule, before_settle=True, decay=psi_decay, step_decay=0.0)
    return g.to_spec(optimizer)


compare("direct Kolen-Pollack feedback with Psi decay", dkp(dp.SGD(lr=1e-2, decay=1e-3), "hebbian", 1e-3), 4, 2)
compare("direct feedback propagation", dkp(dp.AdamW(lr=1e-3, decay=1e-3), "chain", 0.0), 4, 2)
def feedback_alignment(optimizer):
    g = dp.Graph(inference_rate=0.1)
    states = [g.input(6), g.hidden(8, "tanh"), g.hidden(8, "tanh"), g.output(3)]
    for i, (a, b) in enumerate(zip(states, states[1:])):
        g.connect(a, b, random_feedback=i > 0)
    g.start_from_zero()
    g.update_from_fresh_errors()
    return g.to_spec(optimizer)


compare("random feedback matrices (GaussSeidelPCN)", feedback_alignment(dp.SGD(lr=1e-2, decay=1e-3)), 4, 3)
compare("random feedback matrices, AdamW", feedback_alignment(dp.AdamW(lr=1e-3, decay=1e-3)), 4, 3)
def conv_precision(optimizer):
    g = dp.Graph(inference_rate=0.1)
    x = g.input(2 * 6 * 6)
    h = g.hidden(4 * 6 * 6, "tanh", precision=5e-2, precision_order="after_refresh")
    y = g.output(3 * 3 * 3)
    g.conv(x, h, shape=(2, 6, 6), kernel=3, out_channels=4, padding=1)
    g.conv(h, y, shape=(4, 6, 6), kernel=(3, 3), out_channels=3, stride=2, padding=1)
    g.start_from_zero()
    g.update_from_last_step()
    g.center_weights()
    return g.to_spec(optimizer)


compare("convolution with refreshed precision and centering", conv_precision(dp.SGD(lr=1e-2, decay=1e-3)), 4, 3)
compare("energy readout", {**cases.fullpcn_spec(S, A, fl=1e-2), "energy": True}, 4, 2)
compare("energy readout with precision and a zero start", {**cases.discriminative_spec(S, A, order="after_weights", zero_start=True), "energy": True}, 4, 3)
compare("energy readout on convolutions", {**cases.conv_spec((2, 6, 6), [(4, 3, 1, 1, "tanh"), (3, 3, 2, 1, "linear")], stale_update=True), "energy": True}, 4, 2)
DIAMOND = [("x", 5, "linear"), ("a", 6, "tanh"), ("b", 6, "tanh"), ("c", 7, "tanh"), ("y", 3, "linear")]
compare("diamond graph", cases.graph_spec(DIAMOND, [("x", "a"), ("x", "b"), ("a", "c"), ("b", "c"), ("c", "y")], opt="adamw", lr=1e-3), 4, 2)

RATE_SPEC = cases.fullpcn_spec(S, A, feedback="off")
for capture in ("0", "1"):
    os.environ["DEEPITY_GRAPH_CAPTURE"] = capture
    mode = "graph capture" if capture == "1" else "eager launches"
    rng = np.random.default_rng(0)
    m = dy.GraphModel(RATE_SPEC, 4, "cuda")
    for k, shape in RATE_SPEC["params"].items():
        m.set_param(k, rng.normal(scale=0.3, size=shape).astype(np.float32).ravel())
    m.seat()
    names = list(RATE_SPEC["params"])
    before = {k: m.get_param(k).copy() for k in names}
    for rate in ("lr", "decay", "fl"):
        m.set_scalar(rate, 0.0)
    m.train_step(*data(RATE_SPEC, 4, rng), 2)
    check(f"({mode}) zeroing lr, decay and fl freezes every parameter", all(np.array_equal(before[k], m.get_param(k)) for k in names))
    m.set_scalar("lr", 0.05)
    m.train_step(*data(RATE_SPEC, 4, rng), 2)
    check(f"({mode}) a rate raised afterwards takes effect", any(not np.array_equal(before[k], m.get_param(k)) for k in names))

if "--time" in sys.argv:
    sizes, acts = [784, 512, 512, 10], ["tanh", "tanh", "linear"]
    spec = cases.fullpcn_spec(sizes, acts, opt="adamw", loss="ce", feedback="off", lr=1e-3)
    layers = lambda: [l for i in range(3) for l in (dp.Linear(sizes[i], sizes[i + 1]), *([dp.TanH()] if i < 2 else []))]

    def per_step(step, x, y):
        for _ in range(5):
            step(x, y)
        t = time.perf_counter()
        for _ in range(30):
            step(x, y)
        return (time.perf_counter() - t) / 30 * 1e3

    for B in (1, 250, 1000):
        x, y = data(spec, B, np.random.default_rng(0))
        rows = []
        for dev in ("cpu", "cuda"):
            for capture in ("0", "1") if dev == "cuda" else ("0",):
                os.environ["DEEPITY_GRAPH_CAPTURE"] = capture
                m = dy.GraphModel(spec, B, dev)
                label = "GraphModel cpu" if dev == "cpu" else f"GraphModel cuda, {'graph capture' if capture == '1' else 'eager launches'}"
                rows.append((label, per_step(lambda a, b: m.train_step(a, b, 2), x, y)))
        try:
            net = dp.FullPCN(*layers(), batch_size=B, device="cuda")
            net.configure(seed=5, learning_rate=1e-3, inference_rate=0.1, optimizer="AdamW", use_cross_entropy=True)
            xs, ys = (x, y) if B > 1 else (x[0], y[0])
            rows.append(("FullPCN cuda", per_step(lambda a, b: net.train_step(xs, ys, inference_steps=2), x, y)))
        except (AttributeError, RuntimeError) as err:
            print(f"time: FullPCN cuda unavailable: {err}")
        for label, ms in rows:
            print(f"time: batch {B:5d} {label:38s} {ms:8.3f} ms per train step (T=2)")

sys.exit(1 if fails else 0)
