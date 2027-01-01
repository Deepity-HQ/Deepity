"""DKPPCN on the graph model: the same layer-list constructor and configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._interop import InputArray
from .graph import Graph
from .GraphFullPCN import _OPTIMIZERS, GraphFullPCN
from .layer import Activation, Layer


class GraphDKPPCN(GraphFullPCN):
    """DKPPCN built on `Graph`: direct feedback with a feedback step before every settling loop.

    Each step first trains the weights into every hidden layer from the output error through the feedback
    matrices Psi, then settles and updates as usual. `psi_rule="kp"` learns Psi from hidden activity times the
    output error (Kolen-Pollack), `"dfp"` pulls each Psi toward the chain of transposed forward weights (SGD for
    Psi only). Supported: cross-entropy, weight centering, the SGD/Adam/AdamW optimizers for W and Psi, CPU and
    CUDA (float32). `predict` is one forward pass, which is also all `DKPPCN.predict` does. `train_step` returns
    the energy of the errors the weights learned from (`energy=False` turns it off).

        net = GraphDKPPCN(Linear(2, 16), TanH(), Linear(16, 1), batch_size=4).configure(learning_rate=0.05)
        net.train_step(X, Y)
    """

    def __init__(self, *architecture: Layer | Activation, batch_size: Optional[int] = None, device: str = "cpu"):
        super().__init__(*architecture, batch_size=64 if batch_size is None else batch_size, device=device)

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        feedback_rate: float = 1e-4,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        psi_optimizer: str = "SGD",
        center_weights: bool = False,
        psi_decay: Optional[float] = None,
        use_cross_entropy: bool = False,
        psi_rule: str = "kp",
        seed: Optional[int] = None,
        energy: bool = True,
    ) -> "GraphDKPPCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        for name, value in (("optimizer", optimizer), ("psi_optimizer", psi_optimizer)):
            if value.upper() not in _OPTIMIZERS:
                raise ValueError(f"unknown {name} '{value}' (use SGD, ADAM or ADAMW)")
        if psi_rule not in ("kp", "dfp"):
            raise ValueError(f'psi_rule must be "kp" or "dfp", got {psi_rule!r}.')
        if psi_rule == "dfp" and psi_optimizer.upper() != "SGD":
            raise ValueError('psi_rule="dfp" needs psi_optimizer="SGD".')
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
        for src, dst in zip(states, states[1:]):
            g.connect(src, dst)
        if center_weights:
            g.center_weights()
        if last >= 1:
            if psi_decay is not None:
                decay = psi_decay
            else:
                decay = lmbda if psi_optimizer.upper() == "ADAMW" else 0.0
            g.feedback(states[-1], rate=feedback_rate, target="chain" if psi_rule == "dfp" else "hebbian",
                       optimizer=psi_optimizer.lower(), before_settle=True, decay=decay, step_decay=0.0)
        self._learning_rate = learning_rate
        self.model = g.compile(self.batch_size, optimizer=_OPTIMIZERS[optimizer.upper()](lr=learning_rate, decay=lmbda),
                               device=self.device, seed=0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, inference_steps: int = 1) -> Optional[float]:
        """One training step on a batch: a feedback step, then `inference_steps` settling steps and the update."""
        return super().train_step(X, Y, inference_steps)

    def predict(self, X: InputArray, inference_steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The output layer's beliefs for a batch, [batch, out]. One forward pass, so `inference_steps` has no effect."""
        return super().predict(X)
