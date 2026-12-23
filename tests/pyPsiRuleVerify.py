"""DKPPCN psi_rule="dfp": Psi starts on the chain of transposed weights, keeps tracking it while training,
the default rule is unchanged, bad settings raise, and a saved model keeps the rule.
Run from the repo root with the built extension importable."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

fails = []


def check(name, ok):
    print(("PASSED" if ok else "FAILED") + ": " + name)
    if not ok:
        fails.append(name)


B = 8
rng = np.random.default_rng(0)
X = rng.normal(size=(B, 12)).astype(np.float32)
Y = np.eye(4, dtype=np.float32)[rng.integers(0, 4, B)]


def build(rule, optimizer="SGD", **kw):
    net = dp.DKPPCN(dp.Linear(12, 10), dp.TanH(), dp.Linear(10, 10), dp.TanH(), dp.Linear(10, 4), batch_size=B)
    net.configure(learning_rate=1e-2, feedback_rate=5e-2, lmbda=0.0, psi_optimizer=optimizer, psi_rule=rule, **kw)
    net.randomize_weights(3)  # fixes W, but leaves Psi alone
    return net


def chain_error(net):
    """Relative distance between each hidden layer's Psi and W^T Psi_above (Psi_above = I at the output)."""
    hidden = [layer for layer in net.layers if layer.weights is not None and np.size(layer.weights)]
    errs = []
    for i, layer in enumerate(hidden):
        w = np.array(layer.weights)  # (next, size)
        target = w.T if i == len(hidden) - 1 else w.T @ np.array(hidden[i + 1].psi)
        psi = np.array(layer.psi)
        errs.append(float(np.linalg.norm(psi - target) / (np.linalg.norm(target) + 1e-12)))
    return errs


# 1. configure() puts Psi on the chain, then W is re-randomized, so Psi must be well away from it
net = build("dfp")
check("psi_rule is stored", net._flags.get("psi_rule") == "dfp" and net.get_psi_chain())
net.set_psi_rule("dfp")  # setting it again puts Psi back on the chain for the current W
check("Psi sits on the chain right after set_psi_rule", max(chain_error(net)) < 1e-5)

# 2. while training, Psi keeps tracking the moving chain
for _ in range(300):
    net.train_step(X, Y, inference_steps=1)
tracked = max(chain_error(net))
check(f"Psi tracks the chain during training (worst relative error {tracked:.3f})", tracked < 0.2)
w0 = [np.array(layer.weights).copy() for layer in net.layers if np.size(layer.weights)]
for _ in range(50):
    net.train_step(X, Y, inference_steps=1)
w1 = [np.array(layer.weights) for layer in net.layers if np.size(layer.weights)]
check("the weights still train", max(float(np.abs(a - b).max()) for a, b in zip(w0, w1)) > 1e-5)
check("every output is finite", np.isfinite(net.predict(X)).all())

# 3. the default rule is untouched: it does not follow the chain and does not store a flag
kp = build("kp")
for _ in range(300):
    kp.train_step(X, Y, inference_steps=1)
check("the default rule stores no psi_rule flag", "psi_rule" not in kp._flags and not kp.get_psi_chain())
check("the default rule does not sit on the chain", max(chain_error(kp)) > 0.2)

# 4. switching back to kp restores the old behavior flag
net.set_psi_rule("kp")
check("set_psi_rule('kp') turns the chain off", not net.get_psi_chain() and "psi_rule" not in net._flags)

# 5. bad input
for name, call in {
    "an unknown rule": lambda: build("nope"),
    "the chain rule with an Adam Psi": lambda: build("dfp", optimizer="ADAM"),
}.items():
    try:
        call()
        check(f"{name} raises", False)
    except ValueError:
        check(f"{name} raises ValueError", True)

# 6. a saved model keeps the rule
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "dfp.safetensors")
    build("dfp").save(path)
    loaded = dp.load(path)
    check("a saved model keeps psi_rule", loaded.get_psi_chain() and loaded._flags.get("psi_rule") == "dfp")

print("FAILED: " + ", ".join(fails) if fails else "PASSED")
sys.exit(1 if fails else 0)
