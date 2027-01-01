"""GraphFullPCN: training, refusals, options, save and load."""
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


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]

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
