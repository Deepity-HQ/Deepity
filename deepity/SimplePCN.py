"""SimplePCN: a layer-list constructor and a configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._interop import InputArray
from .graph import Graph
from .FullPCN import _OPTIMIZERS, FullPCN, _apply_dist, _check_dist, _split_architecture
from .layer import Activation, Layer, Linear


class SimplePCN(FullPCN):
    """SimplePCN: plain Gaussian energy, no feedback weights.

    A layer predicts the next one as `W act(z) + b`: the activation after a `Linear` applies to that layer's
    output belief before the next weights read it. An Activation after the last Linear is the output activation
    (MSE only). Hidden beliefs start at zero, or at the forward prediction with `projection=True`. `dist` redraws
    every weight matrix but the output layer's, for example `"uniform(-0.3,0.3)"`. Supported: cross-entropy,
    weight centering, momentum settling, muPC, the SGD/Adam/AdamW optimizers, CPU and CUDA (float32). The
    compiled `GraphModel` is `net.model.raw`. `train_step` returns the energy (`energy=False` turns it off), see `Graph.track_energy`.

        net = SimplePCN(Linear(2, 16), TanH(), Linear(16, 1), batch_size=4).configure(learning_rate=0.1)
        net.train_step(X, Y, steps=20)
    """

    def __init__(self, *architecture: Layer | Activation, batch_size: Optional[int] = None, device: str = "cpu"):
        super().__init__(*architecture, batch_size=batch_size, device=device)

    def configure(
        self,
        learning_rate: float = 1e-4,
        inference_rate: float = 1e-4,
        lmbda: float = 1e-4,
        optimizer: str = "SGD",
        seed: Optional[int] = None,
        energy: bool = True,
        dist: str = "normal",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
        use_mu_pc_scaling: bool = False,
        use_momentum: bool = False,
        momentum_beta: float = 0.9,
        projection: bool = False,
    ) -> "SimplePCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        _check_dist(dist)
        if use_cross_entropy and self._pairs[-1][1] != "linear":
            raise ValueError("cross-entropy has its own softmax output: drop the Activation after the last Linear.")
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
                states.append(g.hidden(linear.out_n, act, belief_act=True))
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
        _apply_dist(self.model, dist, 0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, steps: int = 1) -> Optional[float]:
        """One training step on a batch, settling for `steps` iterations before the weights update."""
        return super().train_step(X, Y, steps)

    def predict(self, X: InputArray, steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The output layer's beliefs for a batch, [batch, out]. One forward pass, so `steps` has no effect."""
        return super().predict(X)

    def set_feedback_rate(self, feedback_rate: float) -> None:
        raise NotImplementedError("SimplePCN has no feedback weights.")
