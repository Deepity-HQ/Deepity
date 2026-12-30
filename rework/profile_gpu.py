"""Times GraphModel train steps on one device: python rework/profile_gpu.py BATCH STEPS T [cuda|cpu]."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepity import dy  # noqa: E402
from rework import cases  # noqa: E402

batch, steps, settle = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
device = sys.argv[4] if len(sys.argv) > 4 else "cuda"
sizes, acts = [784, 512, 512, 10], ["tanh", "tanh", "linear"]
spec = cases.fullpcn_spec(sizes, acts, opt="adamw", loss="ce", feedback="off", lr=1e-3)
model = dy.GraphModel(spec, batch, device)
print("ops per phase:", {k: v["ops"] for k, v in model.report()["phases"].items()})
rng = np.random.default_rng(0)
x = rng.normal(size=(batch, 784)).astype(np.float32)
y = np.eye(10, dtype=np.float32)[rng.integers(0, 10, batch)]
for _ in range(10):
    model.train_step(x, y, settle)
start = time.perf_counter()
for _ in range(steps):
    model.train_step(x, y, settle)
mode = "" if device == "cpu" else ("eager" if os.environ.get("DEEPITY_GRAPH_CAPTURE") == "0" else "capture")
print(f"profile: {device} {mode} batch {batch} T={settle}: {(time.perf_counter() - start) / steps * 1e3:.3f} ms/step")
