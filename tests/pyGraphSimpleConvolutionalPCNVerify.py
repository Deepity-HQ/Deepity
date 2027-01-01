"""GraphSimpleConvolutionalPCN: training, refusals, options, save and load."""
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
    return [dp.Convolution(3, 3, 2, 1, 2, 1, 0), dp.TanH(), dp.Convolution(2, 2, 3, 1, 1, 0, 1)]


HP = dict(learning_rate=1e-2, inference_rate=0.1, lmbda=1e-3)

net = dp.GraphSimpleConvolutionalPCN(*stack("two"), input_shape=SHAPE, batch_size=4)
try:
    net.train_step(np.zeros((4, 72), np.float32), np.zeros((4, 27), np.float32))
    check("training before configure() raises", False)
except RuntimeError as e:
    check("training before configure() raises", "GraphSimpleConvolutionalPCN" in str(e))
net.configure(learning_rate=0.01, lmbda=0.0, seed=1)
x = np.random.default_rng(0).normal(size=(4, 72)).astype(np.float32)
y = np.random.default_rng(1).normal(size=(4, 27)).astype(np.float32)
before = np.abs(net.predict(x) - y).mean()
for _ in range(300):
    net.train_step(x, y, 5)
check("training fits a batch", np.abs(net.predict(x) - y).mean() < 0.75 * before)

path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "graph_simple_conv_pcn_verify.dpm")
net.save(path)
back = dp.GraphNetwork.load(path, batch_size=4)
check("a saved model loads and predicts the same", np.abs(back.predict(x) - net.predict(x)).max() < 1e-6)
os.remove(path)

for label, f in (("an unknown optimizer", lambda: dp.GraphSimpleConvolutionalPCN(*stack("two"), input_shape=SHAPE, batch_size=2).configure(optimizer="lion")),
                 ("a first layer that is not a convolution", lambda: dp.GraphSimpleConvolutionalPCN(dp.Linear(4, 2), input_shape=SHAPE, batch_size=2)),
                 ("a configured network configured again", lambda: net.configure())):
    try:
        f()
        check(label + " raises", False)
    except (ValueError, RuntimeError, TypeError):
        check(label + " raises", True)
sys.exit(1 if failed else 0)
