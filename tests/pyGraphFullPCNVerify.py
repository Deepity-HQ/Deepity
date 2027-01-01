"""GraphFullPCN against the legacy FullPCN: same layers, same starting weights, same batches."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

failed = 0


def check(name, ok):
    global failed
    failed += not ok
    print(("PASSED: " if ok else "FAILED: ") + name)


def layers(sizes, acts):
    out = []
    for a, b, act in zip(sizes, sizes[1:], acts):
        out.append(dp.Linear(a, b))
        if act != "linear":
            out.append({"tanh": dp.TanH, "relu": dp.ReLU}[act]())
    return out


def compare(name, sizes, acts, tol, steps=12, B=4, T=3, **kw):
    legacy = dp.FullPCN(*layers(sizes, acts), batch_size=B).configure(seed=5, **kw)
    new = dp.GraphFullPCN(*layers(sizes, acts), batch_size=B).configure(**kw)
    raw = new.model.raw
    for i in range(len(acts)):
        raw.set_param(f"W{i}", np.ascontiguousarray(legacy.layers[i].weights, dtype=np.float32))
        raw.set_param(f"b{i}", np.ascontiguousarray(legacy.layers[i].biases, dtype=np.float32))
    for k in range(1, len(acts)):
        raw.set_param(f"Psi{k}", np.array(legacy.layers[k].psi, dtype=np.float32))
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.standard_normal((B, sizes[0])).astype(np.float32)
        y = rng.standard_normal((B, sizes[-1])).astype(np.float32)
        if kw.get("use_cross_entropy"):
            y = np.eye(sizes[-1], dtype=np.float32)[rng.integers(0, sizes[-1], B)]
        legacy.train_step(x, y, T)
        new.train_step(x, y, T)
    diff = max(np.abs(np.array(legacy.layers[i].weights).ravel() - raw.get_param(f"W{i}")).max() for i in range(len(acts)))
    check(f"{name}: weights match the legacy FullPCN (max diff {diff:.1e})", diff < tol)
    out = np.abs(np.asarray(legacy.predict(x)).reshape(B, -1) - new.predict(x)).max()
    check(f"{name}: predictions match (max diff {out:.1e})", out < tol * 10)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
compare("SGD", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3)
compare("SGD, cross-entropy", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, use_cross_entropy=True)
compare("AdamW", S, A, 1e-4, learning_rate=2e-3, feedback_rate=2e-2, lmbda=1e-3, optimizer="ADAMW")
compare("residual", [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], 1e-5, learning_rate=5e-2, feedback_rate=2e-2,
        lmbda=1e-3, use_residual_connections=True)
compare("iPC", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, use_ipc=True)
compare("ePC", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, use_epc=True)
compare("muPC scaling", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, use_mu_pc_scaling=True)
compare("muPC scaling, AdamW", S, A, 1e-4, learning_rate=2e-3, feedback_rate=2e-2, lmbda=1e-3, use_mu_pc_scaling=True,
        optimizer="ADAMW", psi_optimizer="SGD")
compare("muPC scaling with residuals", [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], 1e-5, learning_rate=5e-2,
        feedback_rate=2e-2, lmbda=1e-3, use_mu_pc_scaling=True, use_residual_connections=True)
compare("momentum", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, use_momentum=True, momentum_beta=0.8)
compare("momentum with residuals", [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], 1e-5, learning_rate=5e-2,
        feedback_rate=2e-2, lmbda=1e-3, use_momentum=True, use_residual_connections=True)
compare("weight centering", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3, center_weights=True)
compare("feedback through the optimizer", S, A, 1e-5, learning_rate=5e-2, feedback_rate=2e-2, lmbda=1e-3,
        feedback_through_optimizer=True)

def trained(**kw):
    n = dp.GraphFullPCN(*layers(S, A), batch_size=4).configure(seed=1, learning_rate=5e-2, feedback_rate=2e-2, **kw)
    for name in n.model.spec["params"]:
        n.model.raw.set_param(name, np.full(n.model.raw.param_size(name), 0.1, np.float32) * (1 + np.arange(n.model.raw.param_size(name)) % 3))
    r = np.random.default_rng(0)
    for _ in range(5):
        n.train_step(r.standard_normal((4, 6)).astype(np.float32), r.standard_normal((4, 3)).astype(np.float32), 3)
    return n


plain, smooth, centered = trained(), trained(use_momentum=True), trained(center_weights=True)
check("momentum changes the result", np.abs(plain.model.raw.get_param("W0") - smooth.model.raw.get_param("W0")).max() > 1e-6)
check("centered rows have zero mean", all(np.abs(centered.model.raw.get_param(f"W{i}").reshape(centered.model.spec["params"][f"W{i}"]).mean(axis=1)).max() < 1e-6 for i in range(3)))
check("uncentered rows do not", np.abs(plain.model.raw.get_param("W0").reshape(8, 6).mean(axis=1)).max() > 1e-4)

net = dp.GraphFullPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "configure" in str(e))
net.configure(learning_rate=0.1, feedback_rate=0.01, lmbda=0.0)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=30, inference_steps=20, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)
check("fit() leaves the learning rate as it was", net._learning_rate == 0.1)
for label, kw in (("bidirectional PC", {"use_bpc": True}),):
    try:
        dp.GraphFullPCN(dp.Linear(2, 4), dp.Linear(4, 1), batch_size=2).configure(**kw)
        check(f"{label} is refused", False)
    except NotImplementedError as e:
        check(f"{label} is refused", "graph model" in str(e))
for label, f in (("a mismatched layer pair", lambda: dp.GraphFullPCN(dp.Linear(2, 4), dp.Linear(5, 1))),
                 ("a wrong batch", lambda: net.predict(np.zeros((3, 2), np.float32))),
                 ("a configured network configured again", lambda: net.configure())):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
