"""SimplePCN: training, refusals, options, save and load."""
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


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=5e-2, inference_rate=0.1, lmbda=1e-3)


def trained(**kw):
    n = dp.SimplePCN(*new_layers(S, A), batch_size=4).configure(seed=1, learning_rate=5e-2, inference_rate=0.1, **kw)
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

net = dp.SimplePCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "SimplePCN" in str(e))
net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, seed=1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=100, inference_steps=50, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)

for label, f in (("cross-entropy with an output activation", lambda: dp.SimplePCN(
                      dp.Linear(2, 4), dp.Linear(4, 3), dp.Sigmoid(), batch_size=2).configure(use_cross_entropy=True)),
                 ("an unknown dist", lambda: dp.SimplePCN(dp.Linear(2, 4), dp.Linear(4, 1), batch_size=2).configure(dist="cauchy")),
                 ("a mismatched layer pair", lambda: dp.SimplePCN(dp.Linear(2, 4), dp.Linear(5, 1))),
                 ("a configured network configured again", lambda: net.configure()),
                 ("a feedback rate", lambda: net.set_feedback_rate(0.1))):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError, NotImplementedError):
        check(label + " raises", True)

out = dp.SimplePCN(dp.Linear(2, 64), dp.TanH(), dp.Linear(64, 1), dp.Sigmoid(), batch_size=4).configure(
    learning_rate=0.05, lmbda=0.0, dist="uniform(-0.3,0.3)", projection=True, seed=3)
w0, w1 = out.model.raw.get_param("W0"), out.model.raw.get_param("W1")
check("dist draws the hidden weights from the range", np.abs(w0).max() <= 0.3 and np.abs(w0).max() > 0.25)
check("dist leaves the output weights on the default draw", abs(w1.std() - 1 / np.sqrt(64)) < 0.05)
pred = out.predict(X)
check("an output Sigmoid bounds the prediction", pred.min() >= 0.0 and pred.max() <= 1.0)
check("projection trains", np.isfinite(out.train_step(X, Y, steps=5)))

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
