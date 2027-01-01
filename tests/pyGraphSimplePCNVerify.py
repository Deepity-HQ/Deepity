"""GraphSimplePCN against the legacy SimplePCN: same layers, same starting weights, same batches."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

failed = 0
ACTS = {"tanh": dp.TanH, "relu": dp.ReLU, "sigmoid": dp.Sigmoid}


def check(name, ok):
    global failed
    failed += not ok
    print(("PASSED: " if ok else "FAILED: ") + name)


def new_layers(sizes, acts):
    out = []
    for a, b, act in zip(sizes, sizes[1:], acts):
        out.append(dp.Linear(a, b))
        if act != "linear":
            out.append(ACTS[act]())
    return out


def legacy_layers(sizes, acts):
    """The legacy builder puts an Activation on the layer feeding the Linear it follows, so each one moves one Linear later."""
    out = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        out.append(dp.Linear(a, b))
        if i > 0 and acts[i - 1] != "linear":
            out.append(ACTS[acts[i - 1]]())
    if acts[-2:-1] and len(acts) > 1 and acts[-2] != "linear":
        out.append(ACTS[acts[-2]]())
    return out


def compare(name, sizes, acts, tol, steps=12, B=4, T=3, **kw):
    legacy_kw = {k: v for k, v in kw.items() if k in ("learning_rate", "inference_rate", "lmbda", "optimizer", "use_cross_entropy", "center_weights")}
    legacy = dp.SimplePCN(*legacy_layers(sizes, acts), batch_size=B).configure(seed=5, **legacy_kw)
    new = dp.GraphSimplePCN(*new_layers(sizes, acts), batch_size=B).configure(**kw)
    raw = new.model.raw
    for i in range(len(acts)):
        raw.set_param(f"W{i}", np.array(legacy.layers[i].weights, dtype=np.float32))
        raw.set_param(f"b{i}", np.array(legacy.layers[i].biases, dtype=np.float32))
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.standard_normal((B, sizes[0])).astype(np.float32)
        y = rng.standard_normal((B, sizes[-1])).astype(np.float32)
        if kw.get("use_cross_entropy"):
            y = np.eye(sizes[-1], dtype=np.float32)[rng.integers(0, sizes[-1], B)]
        legacy.train_step(x, y, T)
        new.train_step(x, y, T)
    diff = max(np.abs(np.array(legacy.layers[i].weights).ravel() - raw.get_param(f"W{i}")).max() for i in range(len(acts)))
    check(f"{name}: weights match the legacy SimplePCN (max diff {diff:.1e})", diff < tol)
    # The legacy predict settles from zero beliefs, which approaches the forward pass the graph model runs.
    out = np.abs(np.asarray(legacy.predict(x, 5000)).reshape(B, -1) - new.predict(x)).max()
    check(f"{name}: predictions match a long-settled legacy predict (max diff {out:.1e})", out < max(tol * 10, 1e-4))


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=5e-2, inference_rate=0.1, lmbda=1e-3)
compare("SGD", S, A, 1e-5, **HP)
compare("SGD, relu", S, ["relu", "relu", "linear"], 1e-5, **HP)
compare("SGD, sigmoid", S, ["sigmoid", "tanh", "linear"], 1e-5, **HP)
compare("SGD, no hidden activation", S, ["linear", "linear", "linear"], 1e-5, **HP)
compare("SGD, one hidden layer", [6, 8, 3], ["tanh", "linear"], 1e-5, **HP)
compare("SGD, cross-entropy", S, A, 1e-5, use_cross_entropy=True, **HP)
compare("AdamW", S, A, 1e-4, optimizer="ADAMW", **{**HP, "learning_rate": 2e-3})
compare("weight centering", S, A, 1e-5, center_weights=True, **HP)


def trained(**kw):
    n = dp.GraphSimplePCN(*new_layers(S, A), batch_size=4).configure(seed=1, learning_rate=5e-2, inference_rate=0.1, **kw)
    r = np.random.default_rng(0)
    for _ in range(5):
        n.train_step(r.standard_normal((4, 6)).astype(np.float32), r.standard_normal((4, 3)).astype(np.float32), 3)
    return n


plain, smooth, mu = trained(), trained(use_momentum=True), trained(use_mu_pc_scaling=True)
w = lambda n: n.model.raw.get_param("W0")
check("momentum changes the result", np.abs(w(plain) - w(smooth)).max() > 1e-6)
check("muPC changes the result and stays finite", np.isfinite(w(mu)).all() and np.abs(w(plain) - w(mu)).max() > 1e-6)

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_simple_pcn_verify.dpm")
plain.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
x = np.random.default_rng(3).standard_normal((4, 6)).astype(np.float32)
check("a saved model loads and predicts the same", np.abs(back.predict(x) - plain.predict(x)).max() < 1e-6)
os.remove(path)

net = dp.GraphSimplePCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphSimplePCN" in str(e))
net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, seed=1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=100, inference_steps=50, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)

for label, f in (("an activation on the output layer", lambda: dp.GraphSimplePCN(dp.Linear(2, 4), dp.Linear(4, 1), dp.TanH())),
                 ("a mismatched layer pair", lambda: dp.GraphSimplePCN(dp.Linear(2, 4), dp.Linear(5, 1))),
                 ("a configured network configured again", lambda: net.configure()),
                 ("a feedback rate", lambda: net.set_feedback_rate(0.1))):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError, NotImplementedError):
        check(label + " raises", True)

g = dp.Graph(0.1, ipc=True)
x0 = g.input(2)
h = g.hidden(4, "tanh", belief_act=True)
y = g.output(1)
g.connect(x0, h)
g.connect(h, y)
try:
    g.compile(2)
    check("a belief activation with iPC is refused", False)
except ValueError as e:
    check("a belief activation with iPC is refused", "plain settle" in str(e))
sys.exit(1 if failed else 0)
