"""GraphModel files: a trainable file resumes training exactly, a run-only file predicts the same (phase 3)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


SIZES, ACTS, B = [6, 8, 8, 3], ["tanh", "tanh", "linear"], 4
rng = np.random.default_rng(9)


def batch():
    return rng.normal(size=(B, 6)).astype(np.float32), rng.normal(size=(B, 3)).astype(np.float32)


def build(spec):
    model = dy.GraphModel(spec, B)
    r = np.random.default_rng(1)
    for name, shape in spec["params"].items():
        model.set_param(name, r.normal(scale=0.3, size=int(np.prod(shape))).astype(np.float32))
    model.seat()
    return model


def params_of(model, spec):
    return {k: model.get_param(k) for k in spec["params"]}


def resume_case(name, spec, T):
    model = build(spec)
    for _ in range(8):
        model.train_step(*batch(), T)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.safetensors")
        model.save(path)
        loaded = dy.GraphModel.load(path, B)
    for _ in range(8):
        x, y = batch()
        model.train_step(x, y, T)
        loaded.train_step(x, y, T)
    a, b = params_of(model, spec), params_of(loaded, spec)
    diff = max(float(np.abs(a[k] - b[k]).max()) for k in a)
    check(f"resume, {name}: eight more steps match an unbroken run (max diff {diff:.1e})", diff == 0.0)


base = cases.fullpcn_spec(SIZES, ACTS, opt="adamw", psi_opt="adam", fl=1e-2, lr=1e-3)
resume_case("AdamW with direct feedback", base, 2)
resume_case("feedback through the optimizer", cases.fullpcn_spec(SIZES, ACTS, opt="adamw", fl=1e-2, lr=1e-3, feedback="sum"), 2)
resume_case("iPC", cases.fullpcn_spec(SIZES, ACTS, opt="adamw", ipc=True, lr=1e-3), 2)
chain = cases.with_chain(cases.fullpcn_spec(SIZES, ACTS, fl=5e-2, lr=1e-2), rate="fl")
resume_case("DFP chain", chain, 2)
orth = cases.with_orthogonality(cases.fullpcn_spec(SIZES, ACTS, lr=1e-2), every=3, rate=0.05)
resume_case("orthogonality job, step count carried", orth, 1)

st = cases.streaming_spec(3, 4, 2, lr=1e-2)
init = {k: rng.normal(scale=0.5, size=v).astype(np.float32) for k, v in st["params"].items()}
a = dy.GraphModel(st, 2)
for k, v in init.items():
    a.set_param(k, v.ravel())
xs = [rng.normal(size=(2, 3)).astype(np.float32) for _ in range(6)]
for x in xs[:3]:
    a.predict(x, 2, advance=True)
for trainable in (True, False):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.safetensors")
        a.save(path, trainable=trainable)
        b = dy.GraphModel.load(path, 2)
    same = all(np.array_equal(a.predict(x, 2, advance=True), b.predict(x, 2, advance=True)) for x in xs[3:])
    check(f"a stream resumes from the file, carried state included ({'trainable' if trainable else 'run-only'})", same)
    for x in xs[:3]:
        a.predict(x, 2, advance=True)


model = build(base)
model.set_scalar("lr", 0.123)
with tempfile.TemporaryDirectory() as d:
    full, lean = os.path.join(d, "full.safetensors"), os.path.join(d, "lean.safetensors")
    model.save(full)
    model.save(lean, trainable=False)
    check("a rate changed before saving is what comes back", abs(dy.GraphModel.load(full, B).get_scalar("lr") - 0.123) < 1e-7)
    stripped = dy.GraphModel.load(lean, B)
    x = batch()[0]
    check("run-only file predicts exactly like the original", np.array_equal(model.predict(x, 3), stripped.predict(x, 3)))
    check("run-only file is smaller than the trainable one", os.path.getsize(lean) < os.path.getsize(full))
    try:
        stripped.train_step(*batch(), 1)
        check("a run-only model refuses to train", False)
    except (RuntimeError, ValueError):
        check("a run-only model refuses to train", True)

    raw = bytearray(open(full, "rb").read())
    at = raw.index(b"feedback_before_settle")
    raw[at] = ord("F")
    bad = os.path.join(d, "bad.safetensors")
    open(bad, "wb").write(raw)
    try:
        dy.GraphModel.load(bad, B)
        check("an edited file is refused", False)
    except (RuntimeError, ValueError):
        check("an edited file is refused", True)

sys.exit(1 if fails else 0)
