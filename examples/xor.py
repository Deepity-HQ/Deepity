"""XOR with GraphFullPCN, then the same network built directly with Graph.

Usage: python examples/xor.py
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import numpy as np

import deepity as dp

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

net = dp.GraphFullPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
net.configure(learning_rate=0.1, inference_rate=0.1, feedback_rate=0.1, lmbda=0.0, seed=0)
for _ in range(3000):
    net.train_step(X, Y, inference_steps=20)
print("GraphFullPCN:", net.predict(X).ravel().round(3))

g = dp.Graph(inference_rate=0.1)
x = g.input(2)
h = g.hidden(16, "tanh")
y = g.output(1, loss="mse")
g.connect(x, h)
g.connect(h, y)
model = g.compile(batch_size=4, optimizer=dp.SGD(lr=0.1))
for _ in range(3000):
    model.train_step(X, Y, inference_steps=20)
print("Graph:       ", model.predict(X).ravel().round(3))
