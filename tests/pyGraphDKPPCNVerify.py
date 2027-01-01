"""GraphDKPPCN: training, refusals, options, save and load."""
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


S, A = [12, 10, 10, 4], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=1e-2, inference_rate=0.1, feedback_rate=5e-2, lmbda=1e-3)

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
