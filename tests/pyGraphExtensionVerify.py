"""Rules written in Python and registered by name: a plain SGD and a momentum optimizer, a periodic job and a settle mode."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


def py_sgd(b, phase, opt, params):
    for q in params:
        if q.decays and opt["decay"]:
            b.emit(phase, "scale", dst=q.ptr, n=q.n, scalar=opt["decay"], c0=1.0, c1=-1.0, guard=opt["decay"])
        g = b.temp(q.n)
        b.emit_gradient(phase, q.grad, g, 1.0)
        b.emit(phase, "axpy", dst=q.ptr, a=g, n=q.n, scalar=opt["lr"], c0=0.0, c1=1.0 / b.batch())


def py_momentum(b, phase, opt, params):
    beta = opt["args"]["beta"]
    for q in params:
        v = b.slot(f"opt/{q.name}.v", q.n)
        if q.decays and opt["decay"]:
            b.emit(phase, "scale", dst=q.ptr, n=q.n, scalar=opt["decay"], c0=1.0, c1=-1.0, guard=opt["decay"])
        g = b.temp(q.n)
        b.emit_gradient(phase, q.grad, g, 1.0)
        b.emit(phase, "scale", dst=v, n=q.n, scalar=beta, c0=0.0, c1=1.0)
        b.emit(phase, "axpy", dst=v, a=g, n=q.n, c0=1.0 / b.batch())
        b.emit(phase, "axpy", dst=q.ptr, a=v, n=q.n, scalar=opt["lr"], c0=0.0, c1=1.0)


dy.register_optimizer("py_sgd", py_sgd)
dy.register_optimizer("py_momentum", py_momentum)

SIZES, ACTS, B = [6, 8, 3], ["tanh", "linear"], 4


def with_opt(spec, kind, **args):
    spec = copy.deepcopy(spec)
    for r in spec["rules"]:
        if r["kind"] == "weights":
            r["opt"]["kind"] = kind
            if args:
                r["opt"]["args"] = args
    return spec


def train(spec, steps=15):
    m = dy.GraphModel(spec, B)
    rng = np.random.default_rng(3)
    for k, shape in spec["params"].items():
        m.set_param(k, rng.normal(scale=0.4, size=shape).astype(np.float32).ravel())
    rng = np.random.default_rng(1)
    for _ in range(steps):
        m.train_step(rng.normal(size=(B, 6)).astype(np.float32), rng.normal(size=(B, 3)).astype(np.float32), 2)
    return m


base = cases.fullpcn_spec(SIZES, ACTS, feedback="off")
a, b = train(base), train(with_opt(base, "py_sgd"))
diff = max(float(np.abs(a.get_param(k) - b.get_param(k)).max()) for k in base["params"])
check(f"an optimizer written in Python matches the built-in SGD (max diff {diff:.1e})", diff < 1e-6)

spec = with_opt(base, "py_momentum", beta="beta")
spec["scalars"]["beta"] = 0.0
zero = train(spec)
diff0 = max(float(np.abs(a.get_param(k) - zero.get_param(k)).max()) for k in base["params"])
check(f"momentum with beta 0 is plain SGD (max diff {diff0:.1e})", diff0 < 1e-6)
spec["scalars"]["beta"] = 0.9
mom = train(spec)
check("momentum with beta 0.9 learns something different", max(float(np.abs(a.get_param(k) - mom.get_param(k)).max()) for k in base["params"]) > 1e-4)

try:
    train(with_opt(base, "no_such_optimizer"))
    check("an unknown optimizer is refused", False)
except (RuntimeError, ValueError) as err:
    check("an unknown optimizer is refused with the registered names", "py_momentum" in str(err))


def bad(b, phase, opt, params):
    b.emit(phase, "nonsense")


dy.register_optimizer("py_bad", bad)
try:
    train(with_opt(base, "py_bad"))
    check("a bad op name is refused", False)
except (RuntimeError, ValueError) as err:
    check("a bad op name is refused and lists the ops", "unknown op" in str(err) and "axpy" in str(err))

sys.exit(1 if fails else 0)
