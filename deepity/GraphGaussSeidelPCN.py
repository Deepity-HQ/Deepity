"""GaussSeidelPCN on the graph model: the same layer-list constructor and configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._interop import InputArray
from .graph import Graph
from .GraphFullPCN import _OPTIMIZERS, GraphFullPCN
from .layer import Activation, Layer


class GraphGaussSeidelPCN(GraphFullPCN):
    """GaussSeidelPCN built on `Graph`: feedback alignment with sequential settling sweeps.

    The error goes back to each hidden layer through a fixed random matrix E, never through W^T, and the weights
    learn from errors recomputed after the last belief update. Hidden beliefs start at zero, or with
    `projection=True` at the forward prediction (`GaussSeidelPCN.train_step_with_projection`); the class trains
    that way only. `steps` counts the legacy Gauss-Seidel steps, and the graph runs `steps - 1` belief updates
    from a zero start, because the first legacy update has no error to act on. Supported: cross-entropy, weight
    centering, the SGD/Adam/AdamW optimizers, CPU and CUDA (float32). `predict` is one forward pass.
    `train_step` returns the energy (`energy=False` turns it off), see `Graph.track_energy`.

        net = GraphGaussSeidelPCN(Linear(2, 16), TanH(), Linear(16, 1), batch_size=4).configure(learning_rate=0.05)
        net.train_step(X, Y, steps=20)
    """

    def __init__(self, *architecture: Layer | Activation, batch_size: Optional[int] = None, device: str = "cpu"):
        super().__init__(*architecture, batch_size=batch_size, device=device)
        self._projection = False

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
        projection: bool = False,
        seed: Optional[int] = None,
        energy: bool = True,
    ) -> "GraphGaussSeidelPCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        if optimizer.upper() not in _OPTIMIZERS:
            raise ValueError(f"unknown optimizer '{optimizer}' (use SGD, ADAM or ADAMW)")
        if self.model is not None:
            raise RuntimeError("this network is already configured. Build a new one.")

        g = Graph(inference_rate)
        if energy and not use_cross_entropy:
            g.track_energy()
        states = [g.input(self._pairs[0][0].in_n)]
        last = len(self._pairs) - 1
        for i, (linear, act) in enumerate(self._pairs):
            if i == last:
                states.append(g.output(linear.out_n, act, loss="ce" if use_cross_entropy else "mse"))
            else:
                states.append(g.hidden(linear.out_n, act))
        for i, (src, dst) in enumerate(zip(states, states[1:])):
            g.connect(src, dst, random_feedback=i > 0)
        if not projection:
            g.start_from_zero()
        g.update_from_fresh_errors()
        if center_weights:
            g.center_weights()
        self._projection = projection
        self._learning_rate = learning_rate
        self.model = g.compile(self.batch_size, optimizer=_OPTIMIZERS[optimizer.upper()](lr=learning_rate, decay=lmbda),
                               device=self.device, seed=0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, steps: int = 2) -> Optional[float]:
        """One training step on a batch, with `steps` Gauss-Seidel steps before the weights update."""
        if steps < 1:
            raise ValueError(f"steps must be at least 1 to train, got {steps}.")
        return super().train_step(X, Y, steps if self._projection else steps - 1)

    def predict(self, X: InputArray, steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The output layer's beliefs for a batch, [batch, out]. One forward pass, so `steps` has no effect."""
        return super().predict(X)

    def set_feedback_rate(self, feedback_rate: float) -> None:
        raise NotImplementedError("GaussSeidelPCN has no learned feedback weights.")
