from __future__ import annotations

from ._backend import dy
from ._serialization import ModelFileMixin
from ._interop import InputArray, to_numpy
from .layer import Layer, Convolution, Activation
from .utils import _fit_with_progress, _resolve_steps, _with_conv_sink
from typing import Optional
import numpy as np
import numpy.typing as npt


class SimpleConvolutionalPCN(ModelFileMixin, dy.SimpleConvPCNetwork):
    """
    Simple convolutional Predictive Coding Network.

    The architecture is declared using Convolution and Activation objects,
    while optimization and inference parameters are supplied through
    configure().
    """

    def __init__(
        self,
        *architecture: Layer | Activation,
        input_shape: tuple[int, int, int],
        batch_size: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        bsz = dy.auto_batch_size() if batch_size is None else batch_size
        self.device = device
        super().__init__(bsz, device)  # pyright: ignore[reportCallIssue]

        self.architecture = architecture
        self.input_shape = input_shape

        self._learning_rate: Optional[float] = None
        self._inference_rate: Optional[float] = None
        self._lambda: Optional[float] = None
        self._optimizer: Optional[str] = None
        self._configured = False

        self._validate_architecture()
        self.architecture = _with_conv_sink(self.architecture, self.input_shape, "SimpleConvolutionalPCN")

    def _validate_architecture(self) -> None:
        if not self.architecture:
            raise ValueError("Architecture cannot be empty.")

        if not isinstance(self.architecture[0], Convolution):
            raise ValueError("Architecture must begin with Convolution.")

        previous_was_activation = False

        for layer in self.architecture:
            if isinstance(layer, Convolution):
                previous_was_activation = False

            elif isinstance(layer, Activation):
                if previous_was_activation:
                    raise ValueError(
                        "Consecutive activation functions are not allowed."
                    )
                previous_was_activation = True

            else:
                raise TypeError(
                    f"Unsupported architecture object: {type(layer).__name__}"
                )

    def _build_backend(self) -> None:
        in_channels, in_height, in_width = self.input_shape

        for i, layer in enumerate(self.architecture):
            if not isinstance(layer, Convolution):
                continue

            activation = "linear"

            if (
                i + 1 < len(self.architecture)
                and isinstance(self.architecture[i + 1], Activation)
            ):
                activation = self.architecture[i + 1].to_string()

            super().add_layer(
                in_channels,
                layer.out_channels,
                in_height,
                in_width,
                layer.kernel_h,
                layer.kernel_w,
                stride_h=layer.stride_h,
                stride_w=layer.stride_w,
                pad_h=layer.pad_h,
                pad_w=layer.pad_w,
                lr=self._learning_rate,
                ir=self._inference_rate,
                lmbda=self._lambda,
                activation=activation,
                activation_deriv="d" + activation,
            )

            added = self[-1]

            if layer.out_channels > 0:
                in_channels = added.out_channels
                in_height = added.out_height
                in_width = added.out_width

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
    ) -> "SimpleConvolutionalPCN":
        """
        Configure network hyperparameters and initialize the backend.
        Must be called once, before train_step()/predict().

        @param learning_rate Learning rate for the forward weights.
        @param inference_rate Inference/settling rate.
        @param lmbda Regularization parameter.
        @param optimizer Optimizer used for the forward weights.
        @param center_weights Re-center each layer's W rows after every weight update.
        @param use_cross_entropy Use softmax cross-entropy error on the output layer. See set_use_cross_entropy().
        """
        if not self._configured and len(self.layers):  # a failed first attempt leaves its layers behind
            raise RuntimeError("configure() failed part-way earlier. Build a new network.")
        if self._configured:  # reconfigure: keep the layers and weights, apply the new settings
            self.set_learning_rate(learning_rate)
            self.set_inference_rate(inference_rate)
            self.set_optimizer(optimizer)
            self.set_lambda(lmbda)
            self.set_center_weights(center_weights)
            self.set_use_cross_entropy(use_cross_entropy)
            return self

        self._learning_rate = learning_rate
        self._inference_rate = inference_rate
        self._lambda = lmbda
        self._optimizer = optimizer

        self._build_backend()

        # The backend requires the optimizer to be selected before compile.
        # Base-class call: the public setter needs _configured, set below.
        super().set_optimizer(optimizer)
        # Compile() must run before RandomizeWeights(): each layer uses its
        # own small, independently-sized arena pre-compile, so randomizing
        # first writes into a buffer Compile() then discards/reorganizes.
        self.compile()
        if not getattr(self, "_defer_randomize", False):  # set by dp.load, which overwrites every weight
            self.randomize_weights()

        self._configured = True
        self.set_center_weights(center_weights)
        self.set_use_cross_entropy(use_cross_entropy)

        return self

    def _current_hyperparameters(self) -> dict:
        return {"learning_rate": self._learning_rate, "inference_rate": self._inference_rate, "lmbda": self._lambda, "optimizer": self._optimizer, "center_weights": self._center_weights, "use_cross_entropy": getattr(self, "_use_cross_entropy", False)}

    def _require_configured(self) -> None:
        if not self._configured:
            raise RuntimeError(
                "SimpleConvolutionalPCN must be configured before use. "
                "Call configure() first."
            )

    def set_use_cross_entropy(self, enabled: bool) -> None:
        """Use softmax cross-entropy error on the output layer: the error is target - softmax(output)
        instead of target - output. Use it for classification. The layer's precision, if the class
        has one, is held at 1 while it is on."""
        self._require_configured()
        super().set_use_cross_entropy(enabled)
        self._use_cross_entropy = enabled

    def set_learning_rate(self, lr: float) -> None:
        """Set the learning rate on every layer."""
        self._require_configured()

        for layer in self.layers:
            layer.set_learning_rate(lr)
        self.invalidate_captured_graphs()

        self._learning_rate = lr

    def set_inference_rate(self, ir: float) -> None:
        """Set the inference/settling rate on every layer."""
        self._require_configured()

        for layer in self.layers:
            layer.set_inference_rate(ir)
        self.invalidate_captured_graphs()

        self._inference_rate = ir

    def set_lambda(self, lmbda: float) -> None:
        """Set the regularization parameter on every layer."""
        self._require_configured()

        for layer in self.layers:
            layer.set_lambda(lmbda)
        self.invalidate_captured_graphs()

        self._lambda = lmbda

    def set_optimizer(self, optimizer: str) -> None:
        """Set the optimizer used for the forward weights."""
        self._require_configured()
        super().set_optimizer(optimizer)
        self._optimizer = optimizer

    def train_step(
        self,
        X: InputArray,
        Y: InputArray,
        steps: int,
    ) -> float:
        """Run one training step on a single batch, settling for
        `steps` iterations before updating weights.
        @return Total settling energy accumulated over `steps`."""
        self._require_configured()
        return super().train_step(to_numpy(X, np.float32).flatten(), to_numpy(Y, np.float32).flatten(), steps)

    def predict(
        self,
        X: InputArray,
        steps: int,
    ) -> npt.NDArray[np.float32]:
        """Run inference on `X`, settling for `steps` iterations.
        @return The terminal layer's beliefs."""
        self._require_configured()
        return super().predict(to_numpy(X, np.float32).flatten(), steps)

    def train_step_with_projection(
        self,
        X: InputArray,
        Y: InputArray,
        steps: int,
    ) -> float:
        """Same as train_step(), but initializes every layer's
        beliefs via a forward projection pass first."""
        self._require_configured()
        return super().train_step_with_projection(
            to_numpy(X, np.float32).flatten(),
            to_numpy(Y, np.float32).flatten(),
            steps,
        )

    def predict_with_projection(
        self,
        X: InputArray,
        steps: int,
    ) -> npt.NDArray[np.float32]:
        """Same as predict(), but initializes every layer's beliefs via a forward projection
        pass first. That pass is the whole answer, so `steps` has no effect."""
        self._require_configured()
        return super().predict_with_projection(
            to_numpy(X, np.float32).flatten(),
            steps,
        )

    def fit(
        self,
        X: InputArray,
        Y: InputArray,
        epochs: int,
        inference_steps: int = 1,
        initial_lr: Optional[float] = None,
        decay_rate: float = 1.0,
        shuffle: bool = True,
        seed: Optional[int] = None,
        verbose: bool = True,
        steps: Optional[int] = None,
    ) -> "SimpleConvolutionalPCN":
        """Train for multiple epochs over (X, Y), batching by
        `self.batch_size` and printing a progress bar."""
        self._require_configured()

        if initial_lr is None:
            if self._learning_rate is None:
                raise RuntimeError("Learning rate has not been configured.")
            initial_lr = self._learning_rate

        inference_steps = _resolve_steps(inference_steps, steps)
        _fit_with_progress(
            self,
            to_numpy(X, np.float32),
            to_numpy(Y, np.float32),
            epochs,
            inference_steps,
            initial_lr,
            decay_rate,
            shuffle,
            seed,
            verbose,
        )

        return self
