"""SimpleConvolutionalPCN: a layer-list constructor and a configure() call, compiled from a Graph."""

from __future__ import annotations

from typing import Optional

from .ConvolutionalPCN import _OPTIMIZERS, ConvolutionalPCN


class SimpleConvolutionalPCN(ConvolutionalPCN):
    """SimpleConvolutionalPCN: `ConvolutionalPCN` without precision, with a choice of optimizer.

    Hidden beliefs start at zero, or at the forward prediction with `projection=True`. The weights learn from the
    last settling step as it was. Supported: SGD/Adam/AdamW, cross-entropy, weight centering, CPU and CUDA
    (float32). `predict` is one forward pass.

        net = SimpleConvolutionalPCN(Convolution(4, 3, 3, 1, 1, 1, 1), TanH(), Convolution(3, 3, 3, 2, 2, 1, 1),
                                          input_shape=(2, 6, 6), batch_size=4).configure(learning_rate=0.01)
        net.train_step(X, Y, steps=20)
    """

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
    ) -> "SimpleConvolutionalPCN":
        """Builds the graph and compiles it for `batch_size`. Returns the network."""
        if optimizer.upper() not in _OPTIMIZERS:
            raise ValueError(f"unknown optimizer '{optimizer}' (use SGD, ADAM or ADAMW)")
        return self._build(_OPTIMIZERS[optimizer.upper()](lr=learning_rate, decay=lmbda), inference_rate, 0.0,
                           center_weights, use_cross_entropy, projection, seed, energy)
