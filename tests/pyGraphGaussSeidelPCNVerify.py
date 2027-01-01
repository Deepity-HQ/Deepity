"""GraphGaussSeidelPCN: training, refusals, options, save and load."""
import os
import sys
import tempfile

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


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=5e-2, inference_rate=0.1, lmbda=1e-3)

net = dp.GraphGaussSeidelPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
try:
    net.train_step(np.zeros((4, 2), np.float32), np.zeros((4, 1), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphGaussSeidelPCN" in str(e))
net.configure(learning_rate=0.05, inference_rate=0.1, lmbda=0.0, seed=1)
check("the feedback matrix is a param the model saves", "E1" in net.model.spec["params"])
e_before = net.model.raw.get_param("E1").copy()
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
net.fit(np.tile(X, (50, 1)), np.tile(Y, (50, 1)), epochs=100, inference_steps=50, shuffle=False, verbose=False)
check("fit() trains XOR", np.abs(net.predict(X) - Y).max() < 0.3)
check("the feedback matrix never changes", np.array_equal(e_before, net.model.raw.get_param("E1")))

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_gs_pcn_verify.dpm")
net.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
check("a saved model loads and predicts the same", np.abs(back.predict(X) - net.predict(X)).max() < 1e-6)
os.remove(path)

g = dp.Graph(0.1, epc=True)
x0, h, y = g.input(2), g.hidden(4), g.output(1)
g.connect(x0, h)
g.connect(h, y, random_feedback=True)
for label, f in (("random feedback with ePC", lambda: g.compile(2)),
                 ("random feedback with a scale", lambda: dp.Graph().connect(*(lambda q: (q.input(2), q.hidden(3)))(dp.Graph()), random_feedback=True, scale=2.0)),
                 ("a mismatched layer pair", lambda: dp.GraphGaussSeidelPCN(dp.Linear(2, 4), dp.Linear(5, 1))),
                 ("zero steps", lambda: dp.GraphGaussSeidelPCN(dp.Linear(2, 4), batch_size=2).configure().train_step(np.zeros((2, 2), np.float32), np.zeros((2, 4), np.float32), 0))):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
