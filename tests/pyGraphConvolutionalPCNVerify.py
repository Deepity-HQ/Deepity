"""GraphConvolutionalPCN against the legacy ConvolutionalPCN: same layers, same starting weights, same batches."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402

failed = 0
SHAPE = (2, 6, 6)


def check(name, ok):
    global failed
    failed += not ok
    print(("PASSED: " if ok else "FAILED: ") + name)


def stack(kind):
    if kind == "two":
        return [dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.TanH(), dp.Convolution(3, 3, 3, 2, 2, 1, 1)]
    if kind == "three":
        return [dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.ReLU(), dp.Convolution(4, 3, 3, 1, 1, 1, 1), dp.TanH(),
                dp.Convolution(2, 3, 3, 2, 2, 1, 1)]
    return [dp.Convolution(3, 3, 2, 1, 2, 1, 0), dp.TanH(), dp.Convolution(2, 2, 3, 1, 1, 0, 1)]  # rectangular


def compare(name, kind, tol, projection=False, steps=15, B=4, T=3, **kw):
    legacy = dp.ConvolutionalPCN(*stack(kind), input_shape=SHAPE, batch_size=B).configure(**kw)
    new = dp.GraphConvolutionalPCN(*stack(kind), input_shape=SHAPE, batch_size=B).configure(projection=projection, **kw)
    raw = new.model.raw
    init = np.random.default_rng(7)
    n = len([c for c in legacy.layers if np.array(c.weights).size])
    for i in range(n):
        w = init.normal(scale=0.4, size=np.array(legacy.layers[i].weights).shape).astype(np.float32)
        b = init.normal(scale=0.1, size=np.array(legacy.layers[i].biases).shape).astype(np.float32)
        legacy.layers[i].set_weights(w)
        legacy.layers[i].set_biases(b)
        raw.set_param(f"W{i}", w.ravel())
        raw.set_param(f"b{i}", b)
    method = legacy.train_step_with_projection if projection else legacy.train_step
    width_in, width_out = raw.input_width, raw.output_width
    rng = np.random.default_rng(1)
    for _ in range(steps):
        x = rng.normal(size=(B, width_in)).astype(np.float32)
        y = rng.normal(size=(B, width_out)).astype(np.float32)
        if kw.get("use_cross_entropy"):
            y = np.eye(width_out, dtype=np.float32)[rng.integers(0, width_out, B)]
        method(x.ravel(), y.ravel(), T)
        legacy.update_precision()
        new.train_step(x, y, T)
    diff = max(np.abs(np.array(legacy.layers[i].weights).ravel() - raw.get_param(f"W{i}")).max() for i in range(n))
    check(f"{name}: weights match the legacy ConvolutionalPCN (max diff {diff:.1e})", diff < tol)
    out = np.abs(np.asarray(legacy.predict_with_projection(x.ravel(), T)).reshape(B, -1) - new.predict(x)).max()
    check(f"{name}: predictions match (max diff {out:.1e})", out < tol * 10)


HP = dict(learning_rate=1e-2, inference_rate=0.1, lmbda=1e-3)
compare("zero start, no precision", "two", 1e-5, **HP)
compare("projection, no precision", "two", 1e-5, projection=True, **HP)
compare("zero start, precision", "two", 1e-5, precision_rate=5e-2, **HP)
compare("projection, precision", "two", 1e-5, projection=True, precision_rate=5e-2, **HP)
compare("three layers, precision", "three", 1e-5, precision_rate=5e-2, **HP)
compare("rectangular kernels", "rect", 1e-5, precision_rate=5e-2, **HP)
compare("cross-entropy", "two", 1e-5, use_cross_entropy=True, precision_rate=5e-2, **HP)
compare("weight centering", "two", 1e-4, center_weights=True, **HP)

net = dp.GraphConvolutionalPCN(*stack("two"), input_shape=SHAPE, batch_size=4)
try:
    net.train_step(np.zeros((4, 72), np.float32), np.zeros((4, 27), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphConvolutionalPCN" in str(e))
net.configure(learning_rate=0.01, lmbda=0.0, seed=1)
x = np.random.default_rng(0).normal(size=(4, 72)).astype(np.float32)
y = np.random.default_rng(1).normal(size=(4, 27)).astype(np.float32)
before = np.abs(net.predict(x) - y).mean()
for _ in range(300):
    net.train_step(x, y, 5)
check("training fits a batch", np.abs(net.predict(x) - y).mean() < 0.75 * before)

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_conv_pcn_verify.dpm")
net.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
check("a saved model loads and predicts the same", np.abs(back.predict(x) - net.predict(x)).max() < 1e-6)
os.remove(path)

for label, f in (("a first layer that is not a convolution", lambda: dp.GraphConvolutionalPCN(dp.Linear(4, 2), input_shape=SHAPE, batch_size=2)),
                 ("a kernel larger than the input", lambda: dp.GraphConvolutionalPCN(dp.Convolution(2, 9, 9), input_shape=SHAPE, batch_size=2)),
                 ("a configured network configured again", lambda: net.configure())):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError, TypeError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
