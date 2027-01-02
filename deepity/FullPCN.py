"""FullPCN: a layer-list constructor and a configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import re

import numpy as np
import numpy.typing as npt

from ._backend import dy
from ._interop import InputArray, to_numpy
from .graph import SGD, Adam, AdamW, Graph, Model
from .layer import Activation, Layer, Linear
from .utils import _fit_with_progress, _resolve_steps

_OPTIMIZERS = {"SGD": SGD, "ADAM": Adam, "ADAMW": AdamW}
_UNSUPPORTED = {"use_bpc": "bidirectional PC", "bpc_alpha_gen": "bidirectional PC", "bpc_alpha_disc": "bidirectional PC",
                "bpc_input_activation": "bidirectional PC"}


_DIST = re.compile(r"(normal|uniform)\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)")


def _check_dist(dist: str) -> None:
    if dist != "normal" and not _DIST.fullmatch(dist):
        raise ValueError(f"unknown dist '{dist}' (use 'normal', 'normal(mean,std)' or 'uniform(low,high)')")


def _apply_dist(model: Model, dist: str, seed: int) -> None:
    """Redraws every weight matrix except the output layer's from `dist`. The default 'normal' keeps the fan-in
    scaled draw."""
    match = _DIST.fullmatch(dist)
    if not match:
        return
    rng = np.random.default_rng(seed)
    a, b = float(match.group(2)), float(match.group(3))
    weights = [(n, sh) for n, sh in model.spec["params"].items() if n[0] == "W"]
    for name, shape in weights[:-1]:
        draw = rng.normal(a, b, shape) if match.group(1) == "normal" else rng.uniform(a, b, shape)
        model.raw.set_param(name, draw.astype(np.float32))


def _split_architecture(architecture: tuple) -> list[tuple[Linear, str]]:
    """Pairs every Linear with the activation that follows it, and checks the order."""
    if not architecture:
        raise ValueError("FullPCN requires at least one layer.")
    if not isinstance(architecture[0], Linear):
        raise TypeError("Architecture must begin with a Linear layer.")
    pairs: list[tuple[Linear, str]] = []
    for layer in architecture:
        if isinstance(layer, Linear):
            if pairs and pairs[-1][0].out_n != layer.in_n:
                raise ValueError(f"Layer dimensions do not match: {pairs[-1][0].out_n} != {layer.in_n}.")
            pairs.append((layer, "linear"))
        elif isinstance(layer, Activation):
            pairs[-1] = (pairs[-1][0], layer.to_string())
        else:
            raise TypeError(f"Unsupported architecture element: {type(layer).__name__}.")
    return pairs


class FullPCN:
    """FullPCN: direct feedback is always on, and the extras are `configure()` keywords.

    Supported: muPC scaling, residual connections, iPC, ePC, momentum settling, cross-entropy, weight centering,
    the SGD/Adam/AdamW optimizers, `feedback_through_optimizer`, CPU and CUDA (float32). Bidirectional PC raises
    NotImplementedError. The compiled `GraphModel` is `net.model.raw`.

        net = FullPCN(Linear(2, 16), TanH(), Linear(16, 1), batch_size=4).configure(learning_rate=0.1)
        net.train_step(X, Y, inference_steps=20)
    """

    def __init__(self, *architecture: Layer | Activation, batch_size: Optional[int] = None, device: str = "cpu"):
        self.architecture = architecture
        self._pairs = _split_architecture(architecture)
        self.batch_size = dy.auto_batch_size(self._pairs[0][0].in_n, self._pairs[-1][0].out_n) if batch_size is None else batch_size
        self.device = device
        self.model: Optional[Model] = None
        self._learning_rate = 1e-6

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        feedback_rate: float = 1e-4,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        psi_optimizer: str = "SGD",
        use_mu_pc_scaling: bool = False,
        use_residual_connections: bool = False,
        use_ipc: bool = False,
        use_epc: bool = False,
        use_momentum: bool = False,
        momentum_beta: float = 0.9,
        use_cross_entropy: bool = False,
        center_weights: bool = False,
        feedback_through_optimizer: bool = False,
        seed: Optional[int] = None,
        dist: str = "normal",
        energy: bool = True,
        **unsupported,
    ) -> "FullPCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        for key, value in unsupported.items():
            if key not in _UNSUPPORTED:
                raise TypeError(f"configure() got an unexpected keyword argument '{key}'")
            if value:
                raise NotImplementedError(f"{_UNSUPPORTED[key]} is not available on the graph model yet.")
        _check_dist(dist)
        for name, value in (("optimizer", optimizer), ("psi_optimizer", psi_optimizer)):
            if value.upper() not in _OPTIMIZERS:
                raise ValueError(f"unknown {name} '{value}' (use SGD, ADAM or ADAMW)")
        if self.model is not None:
            raise RuntimeError("this network is already configured. Build a new one.")

        g = Graph(inference_rate, ipc=use_ipc, epc=use_epc)
        if energy and not use_cross_entropy and not use_epc:
            g.track_energy()
        states = [g.input(self._pairs[0][0].in_n)]
        last = len(self._pairs) - 1
        for i, (linear, act) in enumerate(self._pairs):
            if i == last:
                states.append(g.output(linear.out_n, act, loss="ce" if use_cross_entropy else "mse"))
            else:
                states.append(g.hidden(linear.out_n, act))
        for i, (src, dst) in enumerate(zip(states, states[1:])):
            g.connect(src, dst, residual=bool(use_residual_connections and 1 <= i <= last - 1))
        if use_mu_pc_scaling:
            g.mu_pc()
        if use_momentum:
            g.momentum(momentum_beta)
        if center_weights:
            g.center_weights()
        if last >= 1:
            g.feedback(states[-1], mode="sum" if feedback_through_optimizer else "step", rate=feedback_rate,
                       optimizer=psi_optimizer.lower())
        self._learning_rate = learning_rate
        self.model = g.compile(self.batch_size, optimizer=_OPTIMIZERS[optimizer.upper()](lr=learning_rate, decay=lmbda),
                               device=self.device, seed=0 if seed is None else seed)
        _apply_dist(self.model, dist, 0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, inference_steps: int = 1) -> Optional[float]:
        """One training step on a batch, settling for `inference_steps` iterations before the weights update.

        Returns the energy of the final beliefs under the updated weights, or None when `energy=False` or the output is
        cross-entropy. Reading the energy waits for the step to finish, so pass `energy=False` to `configure()` to
        keep a GPU run asynchronous.
        """
        net = self._configured()
        net.raw.train_step(self._rows(X, net.raw.input_width), self._rows(Y, net.raw.output_width), inference_steps)
        return net.raw.energy() if net.spec.get("energy") else None

    def predict(self, X: InputArray, inference_steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The terminal layer's beliefs for a batch, [batch, out]. One forward pass, so `inference_steps` has no effect."""
        net = self._configured()
        return net.raw.predict(self._rows(X, net.raw.input_width), net.raw.output_width)

    def fit(self, X: InputArray, Y: InputArray, epochs: int, inference_steps: int = 1, initial_lr: Optional[float] = None,
            decay_rate: float = 1.0, shuffle: bool = True, seed: Optional[int] = None, verbose: bool = True,
            steps: Optional[int] = None) -> "FullPCN":
        """Trains for several epochs over X and Y, in batches of `batch_size`."""
        self._configured()
        _fit_with_progress(self, to_numpy(X, np.float32), to_numpy(Y, np.float32), epochs,
                           _resolve_steps(inference_steps, steps),
                           self._learning_rate if initial_lr is None else initial_lr, decay_rate, shuffle, seed, verbose)
        return self

    def set_learning_rate(self, learning_rate: float) -> None:
        self._configured().set_learning_rate(learning_rate)
        self._learning_rate = learning_rate

    def set_inference_rate(self, inference_rate: float) -> None:
        self._configured().raw.set_scalar("ir", inference_rate)

    def set_feedback_rate(self, feedback_rate: float) -> None:
        self._configured().raw.set_scalar("fl", feedback_rate)

    def save(self, filepath: str, trainable: bool = True) -> None:
        """Writes the model file. Load it with `deepity.GraphNetwork.load`."""
        self._configured().save(filepath, trainable)

    def _configured(self) -> Model:
        if self.model is None:
            raise RuntimeError(f"{type(self).__name__} has not been configured. Call net.configure(...) first.")
        return self.model

    def _rows(self, a: InputArray, width: int) -> np.ndarray:
        a = np.ascontiguousarray(to_numpy(a, np.float32))
        if a.size != self.batch_size * width:
            raise ValueError(f"expected {self.batch_size} rows of {width} values, got {a.size} values")
        return a.reshape(self.batch_size, width)
