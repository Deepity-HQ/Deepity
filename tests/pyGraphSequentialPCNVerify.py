"""GraphSequentialPCN against the legacy SequentialPCN: same layers, same starting weights, same batches."""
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


def layers(sizes, acts):
    out = []
    for a, b, act in zip(sizes, sizes[1:], acts):
        out.append(dp.Linear(a, b))
        if act != "linear":
            out.append(ACTS[act]())
    return out


def compare(name, sizes, acts, tol, projection=False, steps=12, B=4, T=3, **kw):
    legacy = dp.SequentialPCN(*layers(sizes, acts), batch_size=B).configure(**kw)
    new = dp.GraphSequentialPCN(*layers(sizes, acts), batch_size=B).configure(projection=projection, **kw)
    raw = new.model.raw
    for i in range(len(acts)):
        raw.set_param(f"W{i}", np.array(legacy.layers[i].weights, dtype=np.float32))
    method = legacy.train_step_with_projection if projection else legacy.train_step
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.standard_normal((B, sizes[0])).astype(np.float32)
        y = rng.standard_normal((B, sizes[-1])).astype(np.float32)
        if kw.get("use_cross_entropy"):
            y = np.eye(sizes[-1], dtype=np.float32)[rng.integers(0, sizes[-1], B)]
        method(x.ravel(), y.ravel(), T)
        new.train_step(x, y, T)
    diff = max(np.abs(np.array(legacy.layers[i].weights).ravel() - raw.get_param(f"W{i}")).max() for i in range(len(acts)))
    check(f"{name}: weights match the legacy SequentialPCN (max diff {diff:.1e})", diff < tol)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=1e-2, inference_rate=0.1, precision_rate=5e-2, lmbda=1e-3)
compare("zero start, SGD", S, A, 1e-5, **HP)
compare("projection, SGD", S, A, 1e-5, projection=True, **HP)
compare("zero start, AdamW", S, A, 1e-4, optimizer="ADAMW", **HP)
compare("projection, AdamW", S, A, 1e-4, projection=True, optimizer="ADAMW", **HP)
compare("zero start, relu", S, ["relu", "relu", "linear"], 1e-5, **HP)
compare("zero start, cross-entropy", S, A, 1e-5, use_cross_entropy=True, **HP)
compare("zero start, weight centering", S, A, 1e-5, center_weights=True, **HP)


def trained(**kw):
    n = dp.GraphSequentialPCN(*layers(S, A), batch_size=4).configure(**{"seed": 1, "learning_rate": 5e-2, "precision_rate": 5e-2, **kw})
    r = np.random.default_rng(0)
    for _ in range(5):
        n.train_step(r.standard_normal((4, 6)).astype(np.float32), r.standard_normal((4, 3)).astype(np.float32), 3)
    return n


plain, projected, smooth, mu = trained(), trained(projection=True), trained(use_momentum=True), trained(use_mu_pc_scaling=True)
w = lambda n: n.model.raw.get_param("W0")
check("projection changes the result", np.abs(w(plain) - w(projected)).max() > 1e-6)
check("momentum changes the result", np.abs(w(plain) - w(smooth)).max() > 1e-6)
check("a learning precision changes the result", np.abs(w(plain) - w(trained(precision_rate=0.0))).max() > 1e-6)
check("muPC changes the result and stays finite", np.isfinite(w(mu)).all() and np.abs(w(plain) - w(mu)).max() > 1e-6)

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_sequential_pcn_verify.dpm")
plain.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
x = np.random.default_rng(3).standard_normal((4, 6)).astype(np.float32)
check("a saved model loads and predicts the same", np.abs(back.predict(x) - plain.predict(x)).max() < 1e-6)
os.remove(path)

net = dp.GraphSequentialPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphSequentialPCN" in str(e))
net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, precision_rate=0.0, seed=1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=100, inference_steps=50, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)

for label, f in (("a mismatched layer pair", lambda: dp.GraphSequentialPCN(dp.Linear(2, 4), dp.Linear(5, 1))),
                 ("a configured network configured again", lambda: net.configure()),
                 ("a feedback rate", lambda: net.set_feedback_rate(0.1)),
                 ("an unknown optimizer", lambda: dp.GraphSequentialPCN(dp.Linear(2, 4), batch_size=2).configure(optimizer="lion"))):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError, NotImplementedError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
