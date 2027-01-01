"""Phase 0 of the graph-and-rules runtime (docs/design/graph-runtime.md): the spec vocabulary and the NumPy
interpreter: the cases with no dedicated class (DFP chain tracking, shared feedback, orthogonality, streaming) and
the compile-time checks.
Run from the repo root with the built extension importable."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rework import cases  # noqa: E402
from rework.interp import Interpreter, orth_step  # noqa: E402
from rework.spec import from_json, to_json, validate  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


S, A = [6, 8, 8, 3], ["tanh", "tanh", "linear"]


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
