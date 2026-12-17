from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._backend import dy
from ._serialization import ModelFileMixin, build_metadata
from ._interop import InputArray, to_numpy
from .layer import Layer, Linear, Activation
from .utils import _fit_with_progress, _resolve_steps


class GaussSeidelPCN(ModelFileMixin, dy.GaussSeidelPCNetwork):
    """
    A Predictive Coding Network with Gauss-Seidel (sequential-sweep)
    settling dynamics.

    Unlike the fully-synchronous (Jacobi) dynamics used by other PCN
    implementations, Gauss-Seidel settling allows later layers to see
    already-updated values from earlier layers within the same step.

    A full settling step consists of three sweeps:

        1. Update z states.
        2. Recompute predictions using the fresh z states.
        3. Recompute errors using the fresh predictions.

    Feedback goes through E, an independently-initialized, never-updated
    feedback-alignment matrix (Lillicrap et al.), not W transposed, so
    this is feedback alignment, not backprop-style symmetric weight
    transport. The weight update itself (dE/dW) is a true gradient,
    independently verified via finite-difference check
    (tGaussSeidelPCLayerVerify.cpp). E's role in the state-settling
    feedback term is deliberately not a gradient and isn't checked
    against one, matching DirectKPPCN's own Psi.

    Precision-free and AdamW-capable, matching SimplePCN's conventions.
    """

    def __init__(
        self,
        *architecture: Layer | Activation,
        batch_size: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        self.architecture = architecture
        self.device = device
        # NOTE: batch_size is NOT stored as a plain attribute here,
        # dy.GaussSeidelPCNetwork (the C++ base class) exposes `batch_size`
        # as a READ-ONLY property (def_prop_ro, no setter at all). Use a
        # local variable instead; self.batch_size becomes valid and correct
        # automatically once super().__init__() constructs the underlying
        # C++ object. See SimplePCN.__init__ for the same pattern.
        resolved_batch_size = (
            dy.auto_batch_size()
            if batch_size is None
            else batch_size
        )

        self._configured = False
        self._learning_rate = 1e-6
        self._inference_rate = 0.1
        self._lambda = 1e-2
        self._optimizer = "SGD"

        self._validate_architecture()

        super().__init__(resolved_batch_size, device)  # pyright: ignore[reportCallIssue]

    def _validate_architecture(self) -> None:
        """Validate the declarative network architecture."""

        if not self.architecture:
            raise ValueError("Network architecture cannot be empty.")

        if not isinstance(self.architecture[0], Linear):
            raise ValueError(
                "Network architecture must begin with a Linear layer."
            )

        if not isinstance(self.architecture[-1], Linear):
            raise ValueError(
                "Network architecture must end with a Linear layer."
            )

        previous_linear = self.architecture[0]

        for i, component in enumerate(self.architecture[1:], start=1):
            if isinstance(component, Linear):
                if component.in_n != previous_linear.out_n:
                    raise ValueError(
                        f"Dimension mismatch between Linear layers: "
                        f"{previous_linear.out_n} -> {component.in_n}."
                    )

                previous_linear = component

            elif isinstance(component, Activation):
                if i == len(self.architecture) - 1:
                    raise ValueError(
                        "An activation function cannot be the final "
                        "architecture component."
                    )

            else:
                raise TypeError(
                    f"Unsupported architecture component: "
                    f"{type(component).__name__}."
                )

    def _build_backend(self) -> None:
        """
        Translate the declarative architecture into backend PC layers.

        Each Linear layer becomes a backend layer. If an Activation follows
        it, that activation is attached to the backend layer.
        """

        for i, component in enumerate(self.architecture):
            if not isinstance(component, Linear):
                continue

            activation = "linear"

            if (
                i + 1 < len(self.architecture)
                and isinstance(self.architecture[i + 1], Activation)
            ):
                activation = self.architecture[i + 1].to_string()

            super().add_layer(
                component.in_n,
                component.out_n,
                lr=self._learning_rate,
                ir=self._inference_rate,
                lmbda=self._lambda,
                activation=activation,
                activation_deriv="d" + activation,
            )

        # Terminal (sink) layer: without it the last layer's state is the previous layer's prediction,
        # so the last Linear's output width never exists and predict() returns a hidden state.
        terminal_size = next(
            component.out_n
            for component in reversed(self.architecture)
            if isinstance(component, Linear)
        )

        super().add_layer(
            terminal_size,
            0,
            lr=self._learning_rate,
            ir=self._inference_rate,
            lmbda=self._lambda,
            activation="linear",
            activation_deriv="dlinear",
        )

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
    ) -> "GaussSeidelPCN":
        """
        Configure the network and build its backend layers.

        Parameters
        ----------
        learning_rate:
            Weight-learning rate.

        inference_rate:
            State-inference rate used during settling.

        lmbda:
            Weight decay (L2 regularization) coefficient.

        optimizer:
            Optimizer to use: SGD, ADAM, or ADAMW.

        center_weights:
            Re-center each layer's W rows after every weight update.

        use_cross_entropy:
            Use softmax cross-entropy error on the output layer instead of squared error. See
            set_use_cross_entropy().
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
        self._optimizer = optimizer.upper()

        self._build_backend()

        super().set_optimizer(self._optimizer)
        # Compile() must run before RandomizeWeights(): each layer uses its
        # own small, independently-sized arena pre-compile, so randomizing
        # first writes into a buffer Compile() then discards/reorganizes.
        super().compile()
        if not getattr(self, "_defer_randomize", False):  # set by dp.load, which overwrites every weight
            super().randomize_weights()

        self._configured = True
        self.set_center_weights(center_weights)
        self.set_use_cross_entropy(use_cross_entropy)

        return self

    def _file_metadata(self) -> dict[str, str]:
        return build_metadata(self, "GaussSeidelPCN", self._current_hyperparameters(), None, {"terminal_layer": True})

    def _current_hyperparameters(self) -> dict:
        return {"learning_rate": self._learning_rate, "inference_rate": self._inference_rate, "lmbda": self._lambda, "optimizer": self._optimizer, "center_weights": self._center_weights, "use_cross_entropy": getattr(self, "_use_cross_entropy", False)}

    def _require_configured(self) -> None:
        if not self._configured:
            raise RuntimeError(
                "The network must be configured before use. "
                "Call net.configure(...) first."
            )

    def set_lambda(self, lmbda: float) -> None:
        """Set the weight-decay parameter on every layer."""
        self._require_configured()

        for layer in self.layers:
            layer.set_lambda(lmbda)
        self.invalidate_captured_graphs()

        self._lambda = lmbda

    def set_use_cross_entropy(self, enabled: bool) -> None:
        """Use softmax cross-entropy error on the output layer: the error is target - softmax(output)
        instead of target - output. Use it for classification. The layer's precision, if the class
        has one, is held at 1 while it is on."""
        self._require_configured()
        super().set_use_cross_entropy(enabled)
        self._use_cross_entropy = enabled

    def set_optimizer(self, optimizer: str) -> None:
        """Set the optimizer: SGD, ADAM, or ADAMW."""

        self._require_configured()

        self._optimizer = optimizer.upper()
        super().set_optimizer(self._optimizer)

    def set_learning_rate(self, lr: float) -> None:
        """Set the learning rate on every backend layer."""

        self._require_configured()

        self._learning_rate = lr
        super().set_learning_rate(lr)

    def set_inference_rate(self, ir: float) -> None:
        """Set the inference rate on every backend layer."""

        self._require_configured()

        self._inference_rate = ir

        for layer in self.layers:
            layer.set_inference_rate(ir)
        self.invalidate_captured_graphs()

    def compile(self) -> None:
        """Compile the backend network."""

        self._require_configured()
        super().compile()

    def randomize_weights(self, seed: Optional[int] = None, dist: str = "normal") -> None:
        """Randomize all network weights. `seed` gives a reproducible run;
        `dist` e.g. "normal(0,1)" or "uniform(-0.3,0.3)" (the default
        "normal" has no "(a,b)" and so deliberately falls back to each
        layer's own existing init)."""

        self._require_configured()
        super().randomize_weights(seed, dist)

    def train_step(
        self,
        X: InputArray,
        Y: InputArray,
        steps: int,
    ) -> float:
        """
        Perform one training step using zero-initialized hidden states.

        Hidden layers are reset for each batch and then settled using
        Gauss-Seidel dynamics.

        @return Total settling energy accumulated over `steps`.
        """

        self._require_configured()

        return super().train_step(
            to_numpy(X, np.float32).flatten(),
            to_numpy(Y, np.float32).flatten(),
            steps,
        )

    def train_step_with_projection(
        self,
        X: InputArray,
        Y: InputArray,
        steps: int,
    ) -> float:
        """
        Perform one training step using forward-projection initialization.

        Hidden layers are initialized from a genuine forward pass through
        the current weights before Gauss-Seidel settling.
        """

        self._require_configured()

        return super().train_step_with_projection(
            to_numpy(X, np.float32).flatten(),
            to_numpy(Y, np.float32).flatten(),
            steps,
        )

    def predict(
        self,
        X: InputArray,
        steps: int,
    ) -> npt.NDArray[np.float32]:
        """Return the terminal-layer beliefs. This is one forward pass and `steps` has no effect,
        because the forward projection leaves every error at zero."""

        self._require_configured()

        return np.asarray(
            super().predict(to_numpy(X, np.float32).flatten(), steps)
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
    ) -> "GaussSeidelPCN":
        """
        Run multi-epoch training with a live Rich progress display.

        If initial_lr is omitted, the learning rate supplied to configure()
        is used.
        """

        self._require_configured()

        if initial_lr is None:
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
