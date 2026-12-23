"""Phase 0 of the graph-and-rules runtime (docs/design/graph-runtime.md): the spec vocabulary and the NumPy
interpreter. Part A checks that specs reproduce the C++ FullPCN and the C++ DFP chain. Part B checks the cases
that have no C++ class today (shared feedback, orthogonality, streaming) and the compile-time checks.
Run from the repo root with the built extension importable."""
import copy
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from rework import cases  # noqa: E402
from rework.interp import Interpreter, orth_step  # noqa: E402
from rework.spec import from_json, to_json, validate  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


ACT = {"tanh": dp.TanH, "relu": dp.ReLU, "linear": None}


def cpp_net(sizes, acts, B, **kw):
    layers: list[Any] = []
    for i in range(len(sizes) - 1):
        layers.append(dp.Linear(sizes[i], sizes[i + 1]))
        if ACT[acts[i]] is not None:
            layers.append(ACT[acts[i]]())
    net = dp.FullPCN(*layers, batch_size=B)
    net.configure(seed=5, **kw)
    return net


def params_of(net, n):
    """W, b and Psi of the n non-terminal layers, in the spec's names."""
    p = {}
    for i in range(n):
        layer = net.layers[i]
        p[f"W{i}"], p[f"b{i}"], p[f"Psi{i}"] = (np.array(layer.weights), np.array(layer.biases), np.array(layer.psi))
    return p


def run_case(name, sizes, acts, B=1, steps=15, T=1, tol=2e-4, loss="mse", spec_kw=None, **cfg):
    n = len(sizes) - 1
    scalars = dict(lr=1e-2, ir=0.1, fl=1e-2, decay=1e-3)
    kw = dict(learning_rate=scalars["lr"], inference_rate=scalars["ir"], feedback_rate=scalars["fl"],
              lmbda=scalars["decay"], use_cross_entropy=(loss == "ce"))
    kw.update(cfg)
    net = cpp_net(sizes, acts, B, **kw)
    sk = dict(loss=loss, residual=kw.get("use_residual_connections", False), ipc=kw.get("use_ipc", False),
              epc=kw.get("use_epc", False), opt=kw.get("optimizer", "SGD").lower(), psi_opt=kw.get("psi_optimizer", "SGD").lower(),
              feedback="sum" if kw.get("feedback_through_optimizer") else "sgd", **scalars)
    sk.update(spec_kw or {})
    interp = Interpreter(cases.fullpcn_spec(sizes, acts, **sk), params_of(net, n))
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(steps):
        x = rng.normal(size=(B, sizes[0])).astype(np.float32)
        t = rng.integers(0, sizes[-1], B)
        y = np.eye(sizes[-1], dtype=np.float32)[t] if loss == "ce" else rng.normal(size=(B, sizes[-1])).astype(np.float32)
        net.train_step(x if B > 1 else x[0], y if B > 1 else y[0], inference_steps=T)
        interp.train_step(x, y, steps=T)
    ref = params_of(net, n)
    for k, v in ref.items():
        worst = max(worst, float(np.abs(v - interp.p[k]).max()))
    px = rng.normal(size=(B, sizes[0])).astype(np.float32)
    out = np.array(net.predict(px if B > 1 else px[0])).reshape(B, -1)
    worst_out = float(np.abs(out - interp.predict(px)).max())
    check(f"{name}: params after {steps} steps match the C++ class (max diff {worst:.1e}, predict {worst_out:.1e})",
          worst < tol and worst_out < tol)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]
run_case("default, T=1", S, A)
run_case("default, T=0 (full reset)", S, A, T=0)
run_case("default, T=3", S, A, T=3)
run_case("batch of 3", S, A, B=3)
run_case("relu hidden layers", S, ["relu", "relu", "linear"])
run_case("cross-entropy terminal", S, A, loss="ce")
run_case("residual, 3 hidden layers", [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], use_residual_connections=True)
run_case("AdamW weights, SGD Psi", S, A, optimizer="ADAMW")
run_case("Adam weights and Adam Psi", S, A, optimizer="ADAM", psi_optimizer="ADAM")
run_case("AdamW weights and AdamW Psi", S, A, optimizer="ADAMW", psi_optimizer="ADAMW", loss="ce")
run_case("feedback through the optimizer (summed), AdamW", S, A, optimizer="ADAMW", loss="ce", feedback_through_optimizer=True)
run_case("feedback through the optimizer (summed), SGD", S, A, T=0, feedback_through_optimizer=True)
run_case("iPC", S, A, T=2, use_ipc=True)
run_case("ePC", S, A, T=2, use_epc=True)
run_case("ePC with residual connections", [6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], T=2, use_epc=True, use_residual_connections=True)

net = dp.DKPPCN(dp.Linear(6, 8), dp.TanH(), dp.Linear(8, 8), dp.TanH(), dp.Linear(8, 3), batch_size=1)
net.configure(learning_rate=1e-2, feedback_rate=5e-2, lmbda=0.0, psi_rule="dfp")
net.randomize_weights(3)
net.set_psi_rule("dfp")
cp = {}
for i in range(3):
    cp[f"W{i}"], cp[f"b{i}"], cp[f"Psi{i}"] = (np.array(net.layers[i].weights), np.array(net.layers[i].biases), np.array(net.layers[i].psi))
chain_interp = Interpreter(cases.with_chain(cases.fullpcn_spec([6, 8, 8, 3], A, fl=5e-2)), {k: v for k, v in cp.items() if not k.startswith("Psi")} | {f"Psi{i}": np.zeros_like(cp[f"Psi{i}"]) for i in range(3)})
chain_interp.seat_chain()
d = max(float(np.abs(chain_interp.p[f"Psi{i}"] - cp[f"Psi{i}"]).max()) for i in range(3))
check(f"DFP chain: the interpreter seats Psi where C++ DKPPCN does (max diff {d:.1e})", d < 1e-5)

sp = cases.with_chain(cases.fullpcn_spec([6, 8, 8, 3], A, fl=1e-3, lr=1e-3), rate="chain")
sp["scalars"]["chain"] = 0.3
rng = np.random.default_rng(2)
init = {k: rng.normal(scale=0.2, size=v).astype(np.float32) for k, v in sp["params"].items()}
it = Interpreter(sp, init)
it.seat_chain()
for _ in range(100):
    it.train_step(rng.normal(size=(1, 6)), rng.normal(size=(1, 3)), steps=1)
tgt = lambda r: it._chain_target(r)  # noqa: E731
err = max(float(np.linalg.norm(it.p[r["param"]] - tgt(r)) / np.linalg.norm(tgt(r))) for _, r in it.psi_rules)
check(f"DFP chain keeps tracking while training (worst relative error {err:.3f})", err < 0.2)

base = cases.fullpcn_spec([6, 8, 8, 8, 3], ["tanh", "tanh", "tanh", "linear"], residual=True)
shared = cases.with_shared_feedback(base)
init = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in base["params"].items()}
a_it = Interpreter(shared, init)
b_params = copy.deepcopy(init)
for k in ("Psi1", "Psi2"):
    b_params[k] = init["Psi3"].copy()
b_it = Interpreter(base, b_params)
x, y = rng.normal(size=(1, 6)), rng.normal(size=(1, 3))
a_it.train_step(x, y)
b_it.train_step(x, y)
check("shared feedback: Psi1, Psi2 and Psi3 are one array", a_it.p["Psi1"] is a_it.p["Psi3"] and a_it.p["Psi2"] is a_it.p["Psi3"])
check("shared feedback: weights equal the run where every Psi starts equal to the top one",
      all(np.allclose(a_it.p[f"W{i}"], b_it.p[f"W{i}"], atol=1e-6) for i in range(4)))

osp = cases.with_orthogonality(cases.fullpcn_spec([6, 8, 8, 3], A, lr=1e-3), every=2, rate=0.05)
init = {k: rng.normal(scale=0.5, size=v).astype(np.float32) for k, v in osp["params"].items()}
o_it = Interpreter(osp, init)
w_before = o_it.p["W1"].copy()
o_it.train_step(x[:, :1].repeat(6, 1), np.zeros((1, 3)))
check("orthogonality: no step before the job's period", np.allclose(o_it.p["W1"], w_before, atol=0.05))
dev = lambda w: float(np.linalg.norm((w @ w.T if w.shape[0] < w.shape[1] else w.T @ w) - np.eye(min(w.shape))))  # noqa: E731
d0 = dev(o_it.p["W1"])
for _ in range(100):
    o_it.train_step(rng.normal(size=(1, 6)), np.zeros((1, 3)))
check(f"orthogonality: W moves toward orthonormal ({d0:.2f} -> {dev(o_it.p['W1']):.2f})", dev(o_it.p["W1"]) < 0.5 * d0)
w = rng.normal(size=(5, 4)).astype(np.float32)
g = w.T @ w - np.eye(4, dtype=np.float32)
check("orthogonality: the step is W - 4 rate W (W^T W - I)", np.allclose(orth_step(w, np.float32(0.1)), w - 0.4 * (w @ g), atol=1e-6))

st = cases.streaming_spec(3, 4, 2)
init = {k: rng.normal(scale=0.5, size=v).astype(np.float32) for k, v in st["params"].items()}
s_it = Interpreter(st, init)
xs = rng.normal(size=(4, 1, 3)).astype(np.float32)
h = np.zeros((1, 4), np.float32)
ok = True
for t in range(4):
    h = np.tanh(xs[t] @ init["Wx"].T + h @ init["U"].T + init["bh"])
    want = h @ init["Wo"].T + init["bo"]
    ok = ok and np.allclose(s_it.predict(xs[t], advance=True), want, atol=1e-5)
check("streaming: the carried state reproduces a hand-written recurrence", ok)
u0 = s_it.p["U"].copy()
s_it.reset_stream()
for t in range(4):
    s_it.train_step(xs[t], rng.normal(size=(1, 2)), steps=3)  # hidden errors are zero before the first settling step
check("streaming: the temporal weights train", np.abs(s_it.p["U"] - u0).max() > 1e-6)
s_it.reset_stream()
check("streaming: reset_stream clears the carried state", not s_it.prev)

sp = cases.with_shared_feedback(cases.with_orthogonality(base, 5, 0.01))
check("the spec survives a JSON round trip", from_json(to_json(sp)) == sp)
init = {k: rng.normal(scale=0.4, size=v).astype(np.float32) for k, v in sp["params"].items()}
r1, r2 = Interpreter(sp, init), Interpreter(from_json(to_json(sp)), init)
r1.train_step(x, y)
r2.train_step(x, y)
check("a round-tripped spec trains identically", all(np.array_equal(r1.p[k], r2.p[k]) for k in sp["params"]))


def refuses(name, mutate, expect=""):
    sp = cases.fullpcn_spec([6, 8, 8, 3], A)
    mutate(sp)
    try:
        validate(sp)
        check(f"validate refuses {name}", False)
    except ValueError as e:
        check(f"validate refuses {name} ({str(e)[:60]})", expect in str(e))


refuses("a summed feedback error with iPC", lambda s: (s["settle"].update(ipc=True), s["rules"][0]["error"][1].update(apply="sum")))
refuses("iPC together with ePC", lambda s: s["settle"].update(ipc=True, epc=True))
refuses("a feedback param of the wrong shape", lambda s: s["params"].update(Psi1=[3, 8]))
refuses("an alias of a different shape", lambda s: s["rules"].append({"kind": "psi", "param": "Psi0", "target": {"kind": "alias", "of": "Psi1"}}))
refuses("an unknown optimizer", lambda s: s["rules"][0]["opt"].update(kind="rmsprop"))
refuses("a residual edge between different widths", lambda s: s["edges"][0].update(residual=True))
refuses("a cycle in the predict edges", lambda s: (s["params"].update(Wc=[8, 3]), s["edges"].append({"kind": "predict", "src": "y", "dst": "h1", "W": "Wc", "b": None})), expect="cycle")
refuses("a feedback term sourced from a hidden state", lambda s: s["rules"][0]["error"][1].update(source="h1"))

sys.exit(1 if fails else 0)
