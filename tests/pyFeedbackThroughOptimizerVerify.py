"""FullPCN feedback_through_optimizer: the direct-feedback error trains the hidden W and b through the
configured optimizer at learning_rate, and feedback_rate drives Psi only. The default is unchanged, bad
settings raise, and a saved model keeps the option.
Run from the repo root with the built extension importable."""
import os
import sys
import tempfile
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


B = 1
rng = np.random.default_rng(0)
X = rng.normal(size=(40, 8)).astype(np.float32)
Y = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 40)]


def build(through, **kw):
    net = dp.FullPCN(dp.Linear(8, 16), dp.TanH(), dp.Linear(16, 16), dp.TanH(), dp.Linear(16, 4), batch_size=B)
    args: dict[str, Any] = dict(learning_rate=1e-2, feedback_rate=1e-5, inference_rate=0.1, lmbda=0.0, optimizer="ADAMW",
                use_cross_entropy=True, seed=3, feedback_through_optimizer=through)
    args.update(kw)
    net.configure(**args)
    return net


def hidden0(net):  # the input-side hidden layer: only the direct-feedback step trains it under cross-entropy
    layer = net.layers[0]
    return np.array(layer.weights).copy(), np.array(layer.biases).copy()


def step(net, steps=1, inference_steps=1):
    for i in range(steps):
        net.train_step(X[i], Y[i], inference_steps=inference_steps)


# 1. flags
off, on = build(False), build(True)
check("the flag is stored", on._flags.get("feedback_through_optimizer") is True and on._impl.get_feedback_through_optimizer())
check("the default stores no flag", "feedback_through_optimizer" not in off._flags and not off._impl.get_feedback_through_optimizer())

# 2. which rate moves the hidden layer: the learning rate (Adam steps ~ lr) or the feedback rate (tiny here)
w0, b0 = hidden0(off)
step(off)
w1, b1 = hidden0(off)
check("default: the hidden W moves only at the tiny feedback rate", 0 < np.abs(w1 - w0).max() < 1e-3)
check("default: the hidden bias never trains", np.array_equal(b0, b1))

w0, b0 = hidden0(on)
step(on)
w1, b1 = hidden0(on)
dw = np.abs(w1 - w0).max()
check(f"on: the hidden W takes an Adam-sized step at learning_rate (max change {dw:.4f})", 0.5e-2 < dw < 1.5e-2)
check("on: the hidden bias trains", np.abs(b1 - b0).max() > 1e-4)

# 3. with no settling and plain SGD the new path at learning rate L equals the old path at feedback rate L
L = 1e-2
old = build(False, optimizer="SGD", learning_rate=1e-3, feedback_rate=L)
new = build(True, optimizer="SGD", learning_rate=L, feedback_rate=L)
w0, _ = hidden0(old)
step(old, inference_steps=0)
step(new, inference_steps=0)
check("SGD, no settling: same hidden W step as the old path", np.allclose(hidden0(old)[0], hidden0(new)[0], atol=1e-6))

# 4. feedback_rate 0 leaves Psi fixed, and the hidden layer still trains (plain direct feedback alignment)
fixed = build(True, feedback_rate=0.0)
psi0 = np.array(fixed.layers[1].psi).copy()
w0, _ = hidden0(fixed)
step(fixed, steps=5)
check("feedback_rate=0: Psi does not move", np.array_equal(psi0, np.array(fixed.layers[1].psi)))
check("feedback_rate=0: the hidden W still trains", np.abs(hidden0(fixed)[0] - w0).max() > 1e-4)

# 5. it learns and stays finite
net = build(True)
step(net, steps=40)
check("outputs are finite after training", np.isfinite(net.predict(X[0])).all())

# 6. turning it off again restores the default path (on a fresh net: Adam momentum from earlier steps would move b)
net = build(True)
net.configure(learning_rate=1e-2, feedback_rate=1e-5, inference_rate=0.1, lmbda=0.0, optimizer="ADAMW",
              use_cross_entropy=True, feedback_through_optimizer=False)
check("configure(False) turns it off", "feedback_through_optimizer" not in net._flags and not net._impl.get_feedback_through_optimizer())
b0 = hidden0(net)[1]
step(net)
check("after turning it off the bias does not train", np.array_equal(b0, hidden0(net)[1]))

# 7. bad combinations
try:
    build(True, use_ipc=True)
    check("feedback_through_optimizer with use_ipc raises", False)
except ValueError:
    check("feedback_through_optimizer with use_ipc raises ValueError", True)

try:
    on.set_use_ipc(True)
    check("turning iPC on while it is enabled raises", False)
except (ValueError, RuntimeError):
    check("turning iPC on while it is enabled raises", True)

# 8. a saved model keeps it
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "fto.safetensors")
    build(True).save(path)
    loaded = dp.load(path)
    check("a saved model keeps the option", loaded._impl.get_feedback_through_optimizer() and loaded._flags.get("feedback_through_optimizer") is True)

sys.exit(1 if fails else 0)
