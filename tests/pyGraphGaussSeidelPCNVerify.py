"""GraphGaussSeidelPCN against the legacy GaussSeidelPCN: same layers, same starting weights, same batches."""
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


def compare(name, sizes, acts, tol, projection=False, steps=12, B=4, T=4, **kw):
    legacy = dp.GaussSeidelPCN(*layers(sizes, acts), batch_size=B).configure(**kw)
    new = dp.GraphGaussSeidelPCN(*layers(sizes, acts), batch_size=B).configure(projection=projection, **kw)
    raw = new.model.raw
    with tempfile.TemporaryDirectory() as tmp:
        legacy.save(os.path.join(tmp, "gs.safetensors"))
        tensors = {k: np.array(v) for k, v in dp.deepity.read_tensors(os.path.join(tmp, "gs.safetensors")).items()}
    for i in range(len(acts)):
        raw.set_param(f"W{i}", np.ascontiguousarray(tensors[f"layers.{i}.weight"], dtype=np.float32))
        raw.set_param(f"b{i}", np.ascontiguousarray(tensors[f"layers.{i}.bias"], dtype=np.float32))
        if i > 0:
            raw.set_param(f"E{i}", np.ascontiguousarray(tensors[f"layers.{i}.E"], dtype=np.float32))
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
    check(f"{name}: weights match the legacy GaussSeidelPCN (max diff {diff:.1e})", diff < tol)
    out = np.abs(np.asarray(legacy.predict(x, T)).reshape(B, -1) - new.predict(x)).max()
    check(f"{name}: predictions match (max diff {out:.1e})", out < tol * 10)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
HP = dict(learning_rate=5e-2, inference_rate=0.1, lmbda=1e-3)
compare("zero start, SGD", S, A, 1e-5, **HP)
compare("zero start, one step", S, A, 1e-5, T=1, **HP)
compare("projection, SGD", S, A, 1e-5, projection=True, **HP)
compare("zero start, AdamW", S, A, 5e-4, optimizer="ADAMW", **{**HP, "learning_rate": 2e-3})
compare("projection, AdamW", S, A, 5e-4, projection=True, optimizer="ADAMW", **{**HP, "learning_rate": 2e-3})
compare("zero start, relu", S, ["relu", "relu", "linear"], 1e-5, **HP)
compare("zero start, cross-entropy", S, A, 1e-5, use_cross_entropy=True, **HP)
compare("zero start, weight centering", S, A, 1e-5, center_weights=True, **HP)
compare("zero start, one hidden layer", [6, 8, 3], ["tanh", "linear"], 1e-5, **HP)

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
