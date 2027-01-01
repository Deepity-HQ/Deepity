"""The object API (deepity.Graph) builds the same model as a hand-written spec and rejects mistakes early."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from rework import cases  # noqa: E402

failed = 0


def check(name, ok):
    global failed
    failed += not ok
    print(("PASSED: " if ok else "FAILED: ") + name)


def raises(name, f, text):
    try:
        f()
    except ValueError as e:
        check(name, text in str(e))
        return
    check(name, False)


def mlp(sizes, acts, **kw):
    g = dp.Graph(**kw)
    states = [g.input(sizes[0])] + [g.hidden(w, a) for w, a in zip(sizes[1:-1], acts[:-1])] + [g.output(sizes[-1], acts[-1])]
    for a, b in zip(states, states[1:]):
        g.connect(a, b)
    return g


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net = mlp([2, 16, 1], ["tanh", "linear"], inference_rate=0.1).compile(4, optimizer=dp.SGD(lr=0.1))
for _ in range(3000):
    net.train_step(X, Y, 20)
check("XOR learns through the object API", np.abs(net.predict(X) - Y).max() < 0.25)

# the same weights through a hand-written spec must train identically
for opt, kind in ((dp.SGD(lr=0.05, decay=1e-3), "sgd"), (dp.AdamW(lr=1e-2, decay=1e-3), "adamw")):
    g = mlp([5, 7, 3], ["tanh", "linear"], inference_rate=0.1)
    a = g.compile(4, optimizer=opt, seed=3)
    ref = dp.GraphModel(cases.fullpcn_spec([5, 7, 3], ["tanh", "linear"], feedback="off", opt=kind, lr=opt.lr, decay=opt.decay), 4)
    for name in a.spec["params"]:
        ref.set_param(name, a.raw.get_param(name))
    rng = np.random.default_rng(1)
    for _ in range(10):
        x, y = rng.standard_normal((4, 5)).astype(np.float32), rng.standard_normal((4, 3)).astype(np.float32)
        a.train_step(x, y, 3)
        ref.train_step(x, y, 3)
    diff = max(np.abs(a.raw.get_param(n) - ref.get_param(n)).max() for n in a.spec["params"])
    check(f"{kind}: same weights as the hand-written spec (max diff {diff:.1e})", diff < 1e-6)

# direct feedback, in every flavor, against the hand-written spec
def feedback_case(label, spec_of, **fb):
    g = mlp([5, 6, 6, 3], ["tanh", "tanh", "linear"], inference_rate=0.1)
    g.feedback(g.states[-1], rate=2e-2, **fb)
    a = g.compile(4, optimizer=dp.SGD(lr=0.05, decay=1e-3), seed=5)
    ref = dp.GraphModel(spec_of(cases.fullpcn_spec([5, 6, 6, 3], ["tanh", "tanh", "linear"], feedback={"step": "sgd", "sum": "sum"}[fb.get("mode", "step")],
                                                    lr=0.05, fl=2e-2, decay=1e-3)), 4)
    for name in a.spec["params"]:
        ref.set_param(name, a.raw.get_param(name))
    rng = np.random.default_rng(2)
    for _ in range(10):
        x, y = rng.standard_normal((4, 5)).astype(np.float32), rng.standard_normal((4, 3)).astype(np.float32)
        a.train_step(x, y, 3)
        ref.train_step(x, y, 3)
    diff = max(np.abs(a.raw.get_param(n) - ref.get_param(n)).max() for n in a.spec["params"])
    check(f"feedback, {label}: same weights as the hand-written spec (max diff {diff:.1e})", diff < 1e-5)


feedback_case("hebbian, separate step", lambda s: s)
feedback_case("hebbian, summed into the optimizer", lambda s: s, mode="sum")
feedback_case("chain (DFP)", cases.with_chain, target="chain")
feedback_case("shared", cases.with_shared_feedback, target="shared")

g = mlp([3, 4, 2], ["tanh", "linear"])
raises("feedback from a hidden state", lambda: g.feedback(g.states[1]), "from the output")
g.feedback(g.states[-1])
raises("feedback set twice", lambda: g.feedback(g.states[-1]), "already set")
g = mlp([3, 4, 5, 2], ["tanh", "tanh", "linear"])
g.feedback(g.states[-1], target="shared")
raises("shared feedback with unequal widths", lambda: g.to_spec(), "same width")
raises("an unknown feedback target", lambda: mlp([3, 4, 2], ["tanh", "linear"]).feedback(g.states[-1], target="x"), "unknown feedback target")

# muPC, momentum and centering mistakes
g = mlp([3, 4, 2], ["tanh", "linear"])
g.connect(g.states[0], g.states[2])
raises("mu_pc on a graph that is not a chain", g.mu_pc, "chain")
raises("momentum with ePC", lambda: mlp([3, 4, 2], ["tanh", "linear"], epc=True).momentum(), "ePC")
raises("momentum beta out of range", lambda: mlp([3, 4, 2], ["tanh", "linear"]).momentum(1.5), "beta")
raises("centering with iPC", lambda: mlp([3, 4, 2], ["tanh", "linear"], ipc=True).center_weights(), "ipc")
raises("a non-positive edge scale", lambda: (lambda g: g.connect(g.input(2), g.output(2), scale=0.0))(dp.Graph()), "positive")
spec = mlp([3, 4, 2], ["tanh", "linear"]).to_spec()
spec["settle"]["momentum"] = "beta"
raises("momentum naming a missing scalar", lambda: dp.GraphModel(spec, 2), "momentum needs a scalar")
spec = mlp([3, 4, 2], ["tanh", "linear"]).to_spec()
spec["edges"][0]["scale"] = 0.5
spec["rules"].append({"kind": "psi", "param": "Psi1", "state": "h1", "scale": 0.5,
                      "target": {"kind": "hebbian", "source": "y"}, "opt": {"kind": "adam", "lr": "lr"}})
spec["params"]["Psi1"] = [4, 2]
raises("a Psi scale with Adam", lambda: dp.GraphModel(spec, 2), "Psi scale")

# a muPC, momentum, centered model survives a save and a resume
g = mlp([5, 6, 6, 3], ["tanh", "tanh", "linear"])
g.mu_pc()
g.momentum(0.7)
g.center_weights()
g.feedback(g.states[-1])
orig = g.compile(4, optimizer=dp.SGD(lr=5e-2), seed=2)
r = np.random.default_rng(4)
xb, yb = r.standard_normal((4, 5)).astype(np.float32), r.standard_normal((4, 3)).astype(np.float32)
orig.train_step(xb, yb, 3)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.safetensors")
    orig.save(path)
    back = dp.GraphNetwork.load(path, 4)
    orig.train_step(xb, yb, 3)
    back.train_step(xb, yb, 3)
    diff = np.abs(orig.raw.get_param("W1") - back.raw.get_param("W1")).max()
    check(f"a muPC, momentum and centering model resumes identically (max diff {diff:.1e})", diff < 1e-6)

# conv, pooling, precision, residual
g = dp.Graph()
x, c, h, y = g.input(1 * 8 * 8), g.hidden(4 * 3 * 3, "relu"), g.hidden(6, "tanh", precision=1e-2), g.output(2, loss="ce")
g.conv(x, c, shape=(1, 8, 8), kernel=3, out_channels=4, pool=2)
g.connect(c, h)
g.connect(h, y)
m = g.compile(2, optimizer=dp.AdamW(lr=1e-3))
xb, yb = np.random.default_rng(0).standard_normal((2, 64)).astype(np.float32), np.eye(2, dtype=np.float32)
before = m.raw.get_param("W0").copy()
m.train_step(xb, yb, 3)
check("conv, pool, precision and ce train", not np.allclose(before, m.raw.get_param("W0")) and m.predict(xb).shape == (2, 2))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.safetensors")
    m.save(path)
    back = dp.GraphNetwork.load(path, 2)
    check("a saved model loads and predicts the same", np.allclose(back.predict(xb), m.predict(xb), atol=1e-6))

g = dp.Graph()
raises("a hidden state before the input", lambda: g.hidden(3), "make the input first")
x = g.input(3)
raises("a second input", lambda: g.input(2), "first state")
raises("an unknown activation", lambda: g.hidden(3, "relu6"), "unknown activation")
raises("an unknown loss", lambda: g.output(2, loss="mae"), "unknown loss")
h = g.hidden(4)
raises("a residual edge with unequal widths", lambda: g.connect(x, h, residual=True), "equal widths")
raises("no output", lambda: g.to_spec(), "no output")
y = g.output(2)
raises("a state nothing predicts", lambda: g.to_spec(), "nothing predicts")
raises("a conv with the wrong destination width", lambda: g.conv(x, h, shape=(1, 1, 3), kernel=1, out_channels=2), "produces")
raises("ipc with epc", lambda: dp.Graph(ipc=True, epc=True), "cannot both")
sys.exit(1 if failed else 0)
