"""The energy readout: numpy recomputation of its definition, a fall during training, and the refusals."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

failed = 0
B = 4


def check(name, ok):
    global failed
    failed += not ok
    print(("PASSED: " if ok else "FAILED: ") + name)


def lin():
    return [dp.Linear(6, 8), dp.TanH(), dp.Linear(8, 8), dp.ReLU(), dp.Linear(8, 3)]


def numpy_energy(raw, x, y, z_hidden):
    """0.5 * sum (z - mu)^2 over every state but the input, for the given hidden beliefs."""
    acts = [np.tanh, lambda v: np.maximum(v, 0), lambda v: v]
    z = [x] + z_hidden + [y]
    total = 0.0
    for i, act in enumerate(acts):
        w = raw.get_param(f"W{i}").reshape(z[i + 1].shape[1], z[i].shape[1])
        mu = act(z[i] @ w.T + raw.get_param(f"b{i}"))
        total += 0.5 * float(((z[i + 1] - mu) ** 2).sum())
    return total


def forward_beliefs(raw, x):
    out, z = [], x
    for i, act in enumerate([np.tanh, lambda v: np.maximum(v, 0)]):
        w = raw.get_param(f"W{i}").reshape(-1, z.shape[1])
        z = act(z @ w.T + raw.get_param(f"b{i}"))
        out.append(z)
    return out


rng = np.random.default_rng(3)
x = rng.standard_normal((B, 6)).astype(np.float32)
y = rng.standard_normal((B, 3)).astype(np.float32)
frozen = dict(learning_rate=0.0, lmbda=0.0)

for label, cls, extra in (("GraphFullPCN", dp.GraphFullPCN, dict(feedback_rate=0.0)), ("GraphDKPPCN", dp.GraphDKPPCN, dict(feedback_rate=0.0))):
    net = cls(*lin(), batch_size=B).configure(seed=2, **frozen, **extra)
    for i in range(3):
        net.model.raw.set_param(f"b{i}", rng.standard_normal(net.model.raw.param_size(f"b{i}")).astype(np.float32) * 0.2)
    got = net.train_step(x, y, 0)
    want = numpy_energy(net.model.raw, x, y, forward_beliefs(net.model.raw, x))
    check(f"{label}: no settling from the forward prediction measures only the output error ({got:.4f} vs {want:.4f})",
          abs(got - want) < 1e-3 * max(1.0, want))

for label, cls in (("GraphSimplePCN", dp.GraphSimplePCN), ("GraphSequentialPCN", dp.GraphSequentialPCN)):
    kw = dict(**frozen, seed=2) if cls is dp.GraphSimplePCN else dict(**frozen, precision_rate=0.0, seed=2)
    net = cls(dp.Linear(6, 8), dp.Linear(8, 3), batch_size=B).configure(**kw)
    raw = net.model.raw
    w0, w1 = (raw.get_param("W0").reshape(8, 6), raw.get_param("W1").reshape(3, 8))
    net.model.raw.train_step(x, y, 0)
    got = raw.energy()
    hidden = np.zeros((B, 8), np.float32)
    act = (lambda v: v)
    mu_h = x @ w0.T + raw.get_param("b0")
    mu_y = hidden @ w1.T + raw.get_param("b1")
    want = 0.5 * float(((hidden - mu_h) ** 2).sum() + ((y - mu_y) ** 2).sum())
    check(f"{label}: a zero start measures the error of zero beliefs ({got:.4f} vs {want:.4f})", abs(got - want) < 1e-3 * max(1.0, want))


# every class reports a finite energy that falls while it learns
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
xor = lambda: (dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1))
SHAPE = (2, 6, 6)
cv = lambda: (dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.TanH(), dp.Convolution(3, 3, 3, 2, 2, 1, 1))
cx = np.random.default_rng(0).normal(size=(4, 72)).astype(np.float32)
cy = np.random.default_rng(1).normal(size=(4, 27)).astype(np.float32)
for label, net, xb, yb, steps in (
        ("GraphFullPCN", dp.GraphFullPCN(*xor(), batch_size=4).configure(learning_rate=0.1, lmbda=0.0, seed=1), X, Y, 20),
        ("GraphSimplePCN", dp.GraphSimplePCN(*xor(), batch_size=4).configure(learning_rate=0.05, lmbda=0.0, seed=1), X, Y, 50),
        ("GraphSequentialPCN", dp.GraphSequentialPCN(*xor(), batch_size=4).configure(learning_rate=0.05, lmbda=0.0, precision_rate=0.0, seed=1), X, Y, 50),
        ("GraphDKPPCN", dp.GraphDKPPCN(*xor(), batch_size=4).configure(learning_rate=0.1, feedback_rate=0.01, lmbda=0.0, seed=1), X, Y, 1),
        ("GraphGaussSeidelPCN", dp.GraphGaussSeidelPCN(*xor(), batch_size=4).configure(learning_rate=0.05, lmbda=0.0, seed=1), X, Y, 50),
        ("GraphConvolutionalPCN", dp.GraphConvolutionalPCN(*cv(), input_shape=SHAPE, batch_size=4).configure(learning_rate=0.01, lmbda=0.0, seed=1), cx, cy, 5),
        ("GraphSimpleConvolutionalPCN", dp.GraphSimpleConvolutionalPCN(*cv(), input_shape=SHAPE, batch_size=4).configure(learning_rate=0.01, lmbda=0.0, seed=1), cx, cy, 5)):
    first = net.train_step(xb, yb, steps)
    for _ in range(300):
        last = net.train_step(xb, yb, steps)
    check(f"{label}: the energy is finite and falls with training ({first:.3f} -> {last:.3f})", np.isfinite(last) and last < first)

# what the readout refuses, and the switch
net = dp.GraphFullPCN(*xor(), batch_size=4).configure(energy=False)
check("energy=False turns the readout off", net.train_step(X, Y, 1) is None)
check("cross-entropy turns it off instead of raising", dp.GraphFullPCN(*xor(), batch_size=4).configure(use_cross_entropy=True).train_step(X, Y, 1) is None)
check("ePC turns it off instead of raising", dp.GraphFullPCN(*xor(), batch_size=4).configure(use_epc=True).train_step(X, Y, 1) is None)
for label, build in (("ePC", lambda: dp.Graph(0.1, epc=True).track_energy()),):
    try:
        build()
        check(label + " is refused by the Graph", False)
    except ValueError:
        check(label + " is refused by the Graph", True)
g = dp.Graph(0.1)
a, h, o = g.input(2), g.hidden(3), g.output(1, loss="ce")
g.connect(a, h)
g.connect(h, o)
g.track_energy()
try:
    g.compile(2)
    check("a cross-entropy output is refused by the engine", False)
except ValueError as e:
    check("a cross-entropy output is refused by the engine", "cross-entropy" in str(e))
plain = dp.GraphFullPCN(*xor(), batch_size=4).configure(energy=False)
try:
    plain.model.raw.energy()
    check("reading an energy that was not compiled raises", False)
except Exception as e:
    check("reading an energy that was not compiled raises", "energy" in str(e))

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_energy_verify.dpm")
net = dp.GraphSimplePCN(*xor(), batch_size=4).configure(learning_rate=0.05, seed=1)
net.train_step(X, Y, 3)
net.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
back.raw.train_step(X, Y, 3)
check("a saved model keeps its energy readout", np.isfinite(back.energy()))
os.remove(path)
sys.exit(1 if failed else 0)
