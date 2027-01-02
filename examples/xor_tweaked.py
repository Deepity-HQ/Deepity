"""XOR with SequentialPCN: per-unit precision weighting and weight decay.

Usage: python examples/xor_tweaked.py
"""
import numpy as np

import deepity as pd

X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float32)
Y = np.array([[-1], [1], [1], [-1]], dtype=np.float32)

SETTLING_STEPS = 100

pcn = pd.SequentialPCN(
    pd.layer.Linear(2, 8),
    pd.layer.TanH(),
    pd.layer.Linear(8, 1),
    batch_size=4,
)

pcn.configure(
    learning_rate=0.1,
    inference_rate=0.15,
    precision_rate=0.002,
    lmbda=1e-4,
    optimizer="SGD",
    seed=42,
)

for epoch in range(1500):
    pcn.train_step(X, Y, SETTLING_STEPS)

preds = pcn.predict(X, SETTLING_STEPS)
print("SequentialPCN:", preds.ravel().round(3))
