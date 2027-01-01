"""ConvolutionalPCN on the graph model: the same layer-list constructor and configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._backend import dy
from ._interop import InputArray
from .graph import SGD, Graph
from .GraphFullPCN import _OPTIMIZERS
from .GraphFullPCN import GraphFullPCN
from .layer import Activation, Convolution, Layer


def _conv_stack(architecture: tuple, input_shape: tuple) -> list[tuple[Convolution, str]]:
    """Pairs every Convolution with the activation after it. A trailing Convolution(0, 1, 1) sink is dropped."""
    if not architecture or not isinstance(architecture[0], Convolution):
        raise TypeError("the architecture must begin with a Convolution layer.")
    stack: list[tuple[Convolution, str]] = []
    for layer in architecture:
        if isinstance(layer, Convolution):
            if layer.out_channels > 0:
                stack.append((layer, "linear"))
        elif isinstance(layer, Activation):
            stack[-1] = (stack[-1][0], layer.to_string())
        else:
            raise TypeError(f"Unsupported architecture element: {type(layer).__name__}.")
    _, h, w = input_shape
    for i, (c, _) in enumerate(stack, start=1):
        h, w = (h + 2 * c.pad_h - c.kernel_h) // c.stride_h + 1, (w + 2 * c.pad_w - c.kernel_w) // c.stride_w + 1
        if h < 1 or w < 1:
            raise ValueError(f"convolution {i} is larger than its input, so the output would be empty.")
    return stack


class GraphConvolutionalPCN(GraphFullPCN):
    """ConvolutionalPCN built on `Graph`: every hidden convolution state can learn a per-unit error precision.

    The last convolution's output is the network's output. Hidden beliefs start at zero
    (`ConvolutionalPCN.train_step`), or with `projection=True` at the forward prediction
    (`train_step_with_projection`); the class trains one way only. The weights learn from the last settling step
    as it was. With `precision_rate > 0` every step also updates the precisions from errors recomputed with the
    new weights, which is `train_step` followed by `update_precision()`. `predict` is one forward pass, which is what
    `predict_with_projection` returns. Supported: SGD, cross-entropy, weight centering, CPU and CUDA (float32).
    `train_step` returns the energy (`energy=False` turns it off), see `Graph.track_energy`.

        net = GraphConvolutionalPCN(Convolution(4, 3, 3, 1, 1, 1, 1), TanH(), Convolution(3, 3, 3, 2, 2, 1, 1),
                                    input_shape=(2, 6, 6), batch_size=4).configure(learning_rate=0.01)
        net.train_step(X, Y, steps=20)
    """

    def __init__(self, *architecture: Layer | Activation, input_shape: tuple[int, int, int], batch_size: int,
                 device: str = "cpu"):
        self.architecture = architecture
        self.input_shape = input_shape
        self._stack = _conv_stack(architecture, input_shape)
        self.batch_size = batch_size
        self.device = device
        self.model = None
        self._learning_rate = 1e-6
        self._projection = False

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        precision_rate: float = 0.0,
        lmbda: float = 1e-2,
        center_weights: bool = False,
        use_cross_entropy: bool = False,
        projection: bool = False,
        seed: Optional[int] = None,
        energy: bool = True,
    ) -> "GraphConvolutionalPCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        return self._build(SGD(lr=learning_rate, decay=lmbda), inference_rate, precision_rate, center_weights,
                           use_cross_entropy, projection, seed, energy)

    def _build(self, optimizer, inference_rate, precision_rate, center_weights, use_cross_entropy, projection, seed, energy):
        if self.model is not None:
            raise RuntimeError("this network is already configured. Build a new one.")
        g = Graph(inference_rate)
        if energy and not use_cross_entropy:
            g.track_energy()
        channels, height, width = self.input_shape
        state = g.input(channels * height * width)
        shape = self.input_shape
        last = len(self._stack) - 1
        for i, (layer, act) in enumerate(self._stack):
            out_h = (shape[1] + 2 * layer.pad_h - layer.kernel_h) // layer.stride_h + 1
            out_w = (shape[2] + 2 * layer.pad_w - layer.kernel_w) // layer.stride_w + 1
            size = layer.out_channels * out_h * out_w
            if i == last:
                nxt = g.output(size, act, loss="ce" if use_cross_entropy else "mse")
            else:
                nxt = g.hidden(size, act, precision=precision_rate or None, precision_order="after_refresh")
            g.conv(state, nxt, shape=shape, kernel=(layer.kernel_h, layer.kernel_w), out_channels=layer.out_channels,
                   stride=(layer.stride_h, layer.stride_w), padding=(layer.pad_h, layer.pad_w))
            state, shape = nxt, (layer.out_channels, out_h, out_w)
        if not projection:
            g.start_from_zero()
        g.update_from_last_step()
        if center_weights:
            g.center_weights()
        self._projection = projection
        self._learning_rate = optimizer.lr
        self.model = g.compile(self.batch_size, optimizer=optimizer, device=self.device,
                               seed=0 if seed is None else seed)
        return self

    def train_step(self, X: InputArray, Y: InputArray, steps: int = 1) -> Optional[float]:
        """One training step on a batch, settling for `steps` iterations before the weights update."""
        return super().train_step(X, Y, steps)

    def predict(self, X: InputArray, steps: Optional[int] = None) -> npt.NDArray[np.float32]:
        """The output beliefs for a batch, [batch, out]. One forward pass, so `steps` has no effect."""
        return super().predict(X)

    predict_with_projection = predict

    def set_feedback_rate(self, feedback_rate: float) -> None:
        raise NotImplementedError("ConvolutionalPCN has no feedback weights.")
