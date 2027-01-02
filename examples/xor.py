"""XOR with SimplePCN, then the same problem built directly with Graph.

Usage: python examples/xor.py
"""
import numpy as np

import deepity as pd

X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float32)
Y = np.array([[-1], [1], [1], [-1]], dtype=np.float32)

SETTLING_STEPS = 100

pcn = pd.SimplePCN(
    pd.layer.Linear(2, 8),
    pd.layer.TanH(),
    pd.layer.Linear(8, 1),
    batch_size=4,
)

pcn.configure(
    learning_rate=0.1,
    inference_rate=0.15,
    lmbda=0.0,
    optimizer="SGD",
    seed=42,
)

for epoch in range(1500):
    pcn.train_step(X, Y, SETTLING_STEPS)

preds = pcn.predict(X, SETTLING_STEPS)
print("SimplePCN:", preds.ravel().round(3))

g = pd.Graph(inference_rate=0.15)
x = g.input(2)
h = g.hidden(8, "tanh")
y = g.output(1, loss="mse")
g.connect(x, h)
g.connect(h, y)
model = g.compile(batch_size=4, optimizer=pd.SGD(lr=0.1))
for _ in range(1500):
    model.train_step(X, Y, inference_steps=SETTLING_STEPS)
print("Graph:         ", model.predict(X).ravel().round(3))
