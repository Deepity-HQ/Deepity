"""SequentialPCN on the graph model: the same layer-list constructor and configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._interop import InputArray
from .graph import Graph
from .GraphFullPCN import _OPTIMIZERS, GraphFullPCN
from .layer import Activation, Layer


class GraphSequentialPCN(GraphFullPCN):
    """SequentialPCN built on `Graph`: every hidden state learns a per-unit error precision.

    The output state has no precision. The weights learn from the last settling step as it was, before its
    belief update. By default hidden beliefs start at zero and the precisions update after the weights, which is
    `SequentialPCN.train_step`. `projection=True` starts them at the forward prediction and updates the
    precisions first, which is `SequentialPCN.train_step_with_projection`; the class trains that way only.
    Supported: cross-entropy, weight centering, muPC, momentum, the SGD/Adam/AdamW optimizers, CPU and CUDA
    (float32). `predict` is one forward pass, the fixed point that `SequentialPCN.predict` approaches as its
    `steps` grow. `train_step` returns the energy (`energy=False` turns it off), see `Graph.track_energy`.

        net = GraphSequentialPCN(Linear(2, 16), TanH(), Linear(16, 1), batch_size=4).configure(learning_rate=0.05)
        net.train_step(X, Y, steps=20)
    """

    def __init__(self, *architecture: Layer | Activation, batch_size: Optional[int] = None, device: str = "cpu"):
        super().__init__(*architecture, batch_size=batch_size, device=device)

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        precision_rate: float = 0.01,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
        projection: bool = False,
        use_mu_pc_scaling: bool = False,
        use_momentum: bool = False,
        momentum_beta: float = 0.9,
        seed: Optional[int] = None,
        energy: bool = True,
    ) -> "GraphSequentialPCN":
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
        order = "before_weights" if projection else "after_weights"
        for i, (linear, act) in enumerate(self._pairs):
            if i == last:
                states.append(g.output(linear.out_n, act, loss="ce" if use_cross_entropy else "mse"))
            else:
                states.append(g.hidden(linear.out_n, act, precision=precision_rate, precision_order=order))
        for src, dst in zip(states, states[1:]):
            g.connect(src, dst)
        if not projection:
            g.start_from_zero()
        g.update_from_last_step()
        if use_mu_pc_scaling:
            g.mu_pc()
        if use_momentum:
            g.momentum(momentum_beta)
        if center_weights:
            g.center_weights()
        self._learning_rate = learning_rate
        self.model = g.compile(self.batch_size, optimizer=_OPTIMIZERS[optimizer.upper()](lr=learning_rate, decay=lmbda),
                               device=self.device, seed=0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, steps: int = 1) -> Optional[float]:
        """One training step on a batch, settling for `steps` iterations before the weights update."""
        return super().train_step(X, Y, steps)

    def predict(self, X: InputArray, steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The output layer's beliefs for a batch, [batch, out]. One forward pass, so `steps` has no effect."""
        return super().predict(X)

    def set_precision_rate(self, precision_rate: float) -> None:
        for s in self._configured().spec["states"]:
            if "precision" in s:
                self._configured().raw.set_scalar(s["precision"]["rate"], precision_rate)

    def set_feedback_rate(self, feedback_rate: float) -> None:
        raise NotImplementedError("SequentialPCN has no feedback weights.")
