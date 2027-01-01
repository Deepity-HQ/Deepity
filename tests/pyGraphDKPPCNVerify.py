"""GraphDKPPCN against the legacy DKPPCN: same layers, same starting weights, same batches."""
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


def compare(name, sizes, acts, tol, steps=12, B=4, T=2, **kw):
    legacy = dp.DKPPCN(*layers(sizes, acts), batch_size=B).configure(**kw)
    legacy.randomize_weights(3)
    new = dp.GraphDKPPCN(*layers(sizes, acts), batch_size=B).configure(**kw)
    raw = new.model.raw
    n = len(acts)
    for i in range(n):
        raw.set_param(f"W{i}", np.array(legacy.layers[i].weights, dtype=np.float32))
        raw.set_param(f"b{i}", np.array(legacy.layers[i].biases, dtype=np.float32))
    for i in range(1, n):
        raw.set_param(f"Psi{i}", np.array(legacy.layers[i].psi, dtype=np.float32))
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.standard_normal((B, sizes[0])).astype(np.float32)
        y = rng.standard_normal((B, sizes[-1])).astype(np.float32)
        if kw.get("use_cross_entropy"):
            y = np.eye(sizes[-1], dtype=np.float32)[rng.integers(0, sizes[-1], B)]
        legacy.train_step(x, y, inference_steps=T)
        new.train_step(x, y, T)
    worst = 0.0
    for i in range(n):
        for key, a in (("W", legacy.layers[i].weights), ("b", legacy.layers[i].biases)):
            worst = max(worst, float(np.abs(np.array(a).ravel() - raw.get_param(f"{key}{i}")).max()))
    for i in range(1, n):
        worst = max(worst, float(np.abs(np.array(legacy.layers[i].psi).ravel() - raw.get_param(f"Psi{i}")).max()))
    check(f"{name}: weights, biases and Psi match the legacy DKPPCN (max diff {worst:.1e})", worst < tol)
    out = np.abs(np.asarray(legacy.predict(x)).reshape(B, -1) - new.predict(x)).max()
    check(f"{name}: predictions match (max diff {out:.1e})", out < tol * 10)


S, A = [12, 10, 10, 4], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=1e-2, inference_rate=0.1, feedback_rate=5e-2, lmbda=1e-3)
compare("kp, SGD", S, A, 2e-5, **HP)
compare("kp, SGD, 3 steps", S, A, 2e-5, T=3, **HP)
compare("kp, AdamW", S, A, 2e-5, optimizer="ADAMW", **HP)
compare("kp, Psi with AdamW", S, A, 2e-4, psi_optimizer="ADAMW", **HP)
compare("kp, Psi decay", S, A, 2e-5, psi_decay=1e-3, **HP)
compare("dfp, SGD", S, A, 2e-5, psi_rule="dfp", **HP)
compare("dfp, AdamW", S, A, 2e-5, optimizer="ADAMW", psi_rule="dfp", T=3, **HP)
compare("kp, relu", S, ["relu", "relu", "linear"], 2e-5, **HP)
compare("kp, cross-entropy", S, A, 2e-5, use_cross_entropy=True, **HP)
compare("kp, weight centering", S, A, 2e-5, center_weights=True, **HP)

net = dp.GraphDKPPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1))
check("the batch size defaults to 64", net.batch_size == 64)
net = dp.GraphDKPPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphDKPPCN" in str(e))
net.configure(learning_rate=0.1, feedback_rate=0.01, lmbda=0.0, seed=1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=30, inference_steps=1, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)

for label, f in (("an unknown psi rule", lambda: dp.GraphDKPPCN(dp.Linear(2, 4), batch_size=2).configure(psi_rule="x")),
                 ("dfp with an Adam Psi", lambda: dp.GraphDKPPCN(dp.Linear(2, 4), batch_size=2).configure(psi_rule="dfp", psi_optimizer="ADAM")),
                 ("a configured network configured again", lambda: net.configure())):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
