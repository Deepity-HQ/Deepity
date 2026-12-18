from __future__ import annotations

from ._backend import dy
from ._serialization import ModelFileMixin
from ._serialization import as_path
from ._interop import InputArray, to_numpy
from .layer import Layer, Linear, Activation
from .utils import _fit_with_progress, _resolve_steps
from typing import Optional
import numpy as np
import numpy.typing as npt

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


class SequentialPCN(ModelFileMixin, dy.DiscriminativePCNetwork):
    """
    Sequential Predictive Coding Network.

    The architecture is declared using Linear and Activation objects,
    while optimization and inference parameters are supplied through
    configure().
    """

    def __init__(
        self,
        *architecture: Layer | Activation,
        batch_size: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        # NOTE: batch_size is NOT stored as a plain attribute here,
        # dy.DiscriminativePCNetwork (the C++ base class) exposes
        # `batch_size` as a READ-ONLY property (def_prop_ro, no setter at
        # all). Pass the resolved batch size straight into the base
        # constructor instead; self.batch_size becomes valid and correct
        # automatically once super().__init__() constructs the underlying
        # C++ object. See SimplePCN.__init__ for the same pattern.
        resolved_batch_size = (
            dy.auto_batch_size() if batch_size is None else batch_size
        )
        super().__init__(resolved_batch_size, device)  # pyright: ignore[reportCallIssue]

        self.architecture = architecture

        self._learning_rate: Optional[float] = None
        self._inference_rate: Optional[float] = None
        self._precision_rate: Optional[float] = None
        self._lambda: Optional[float] = None
        self._optimizer: Optional[str] = None
        self._configured = False

        self._validate_architecture()

    def _validate_architecture(self) -> None:
        if not self.architecture:
            raise ValueError("Architecture cannot be empty.")

        if not isinstance(self.architecture[0], Linear):
            raise ValueError("Architecture must begin with Linear.")

        previous_was_activation = False

        for layer in self.architecture:
            if isinstance(layer, Linear):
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
        """
        Translate the declarative architecture into backend PC layers.

        Each Linear layer becomes a backend layer. If an Activation follows
        it, that activation is attached to the backend layer. A final
        terminal (sink) layer is appended so that the network's last layer
        holds the OUTPUT dimension's beliefs, not the last Linear's input
        dimension -- same pattern as SimplePCN._build_backend().
        """
        self._configured = False

        for i, layer in enumerate(self.architecture):
            if not isinstance(layer, Linear):
                continue

            activation = "linear"

            if (
                i + 1 < len(self.architecture)
                and isinstance(self.architecture[i + 1], Activation)
            ):
                activation = self.architecture[i + 1].to_string()

            super().add_layer(
                layer.in_n,
                layer.out_n,
                lr=self._learning_rate,
                ir=self._inference_rate,
                pr=self._precision_rate,
                lmbda=self._lambda,
                activation=activation,
                activation_deriv="d" + activation,
            )

        # Without this, self.layers[-1] is the LAST LINEAR's own layer
        # (its z holds that layer's INPUT dimension, e.g. the hidden
        # width), not a layer whose z actually matches the output
        # dimension -- clamp_state(Y) in train_step()/predict() would
        # then be writing a Y shaped for the output onto a belief
        # buffer sized for the last hidden layer instead.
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
            pr=self._precision_rate,
            lmbda=self._lambda,
            activation="linear",
            activation_deriv="dlinear",
        )

        # Compile() must run before RandomizeWeights(): each layer uses its
        # own small, independently-sized arena pre-compile, so randomizing
        # first writes into a buffer Compile() then discards/reorganizes.
        self.compile()
        if not getattr(self, "_defer_randomize", False):  # set by dp.load, which overwrites every weight
            self.randomize_weights()

        self._configured = True

    def configure(
        self,
        learning_rate: float = 1e-6,
        inference_rate: float = 0.1,
        precision_rate: float = 0.01,
        lmbda: float = 1e-2,
        optimizer: str = "SGD",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
    ) -> "SequentialPCN":
        """
        Configure network hyperparameters and initialize the backend.
        Must be called once, before train_step()/predict().

        @param learning_rate Learning rate for the forward weights.
        @param inference_rate Inference/settling rate.
        @param precision_rate Learning rate for precision weighting.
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
            self.set_precision_rate(precision_rate)
            self.set_optimizer(optimizer)
            self.set_lambda(lmbda)
            self.set_center_weights(center_weights)
            self.set_use_cross_entropy(use_cross_entropy)
            return self

        self._learning_rate = learning_rate
        self._inference_rate = inference_rate
        self._precision_rate = precision_rate
        self._lambda = lmbda
        self._optimizer = optimizer

        self._build_backend()
        self.set_optimizer(optimizer)
        self.set_center_weights(center_weights)
        self.set_use_cross_entropy(use_cross_entropy)

        return self

    def _current_hyperparameters(self) -> dict:
        return {"learning_rate": self._learning_rate, "inference_rate": self._inference_rate, "precision_rate": self._precision_rate, "lmbda": self._lambda, "optimizer": self._optimizer, "center_weights": self._center_weights, "use_cross_entropy": getattr(self, "_use_cross_entropy", False)}

    def _require_configured(self) -> None:
        if not self._configured:
            raise RuntimeError(
                "SequentialPCN must be configured before use. "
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
        """Set the learning rate for the forward weights."""
        self._require_configured()
        super().set_learning_rate(lr)
        self._learning_rate = lr

    def set_inference_rate(self, ir: float) -> None:
        """Set the inference/settling rate on every layer."""
        self._require_configured()
        super().set_inference_rate(ir)
        self._inference_rate = ir

    def set_precision_rate(self, pr: float) -> None:
        """Set the precision-weighting learning rate on every layer."""
        self._require_configured()
        super().set_precision_rate(pr)
        self._precision_rate = pr

    def set_lambda(self, lmbda: float) -> None:
        """Set the regularization parameter on every layer."""
        self._require_configured()
        super().set_lambda(lmbda)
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
        @return The network's energy after the weight update."""
        self._require_configured()

        if steps < 1:
            raise ValueError(f"steps must be at least 1 to train, got {steps}.")

        return super().train_step(to_numpy(X, np.float32).flatten(), to_numpy(Y, np.float32).flatten(), steps)

    def predict(
        self,
        X: InputArray,
        steps: int,
    ) -> npt.NDArray[np.float32]:
        """Run inference on `X`, settling for `steps` iterations.
        @return The terminal layer's beliefs."""
        self._require_configured()

        return np.asarray(super().predict(to_numpy(X, np.float32).flatten(), steps))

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
    ) -> "SequentialPCN":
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

    def fit_iavg(
        self,
        X: InputArray,
        Y: InputArray,
        labels: npt.NDArray[np.int32],
        epochs: int,
        steps: int,
        per_class: int,
        num_classes: int,
        cache_layers: list[tuple[int, int]],
        initial_lr: Optional[float] = None,
        decay_rate: float = 1.0,
        reset_cache_per_epoch: bool = True,
    ) -> "SequentialPCN":
        """Train using I_avg initialization: each requested layer's
        beliefs are seeded from that layer's per-class running mean
        from the previous batch where that class appeared, instead of
        zero-init every batch.

        @param labels Integer class label per sample, same row order as X/Y.
        @param per_class Examples per class per batch; see StreamAlignedBatcher.
        @param num_classes Total number of distinct classes in labels.
        @param cache_layers List of (layer_index, layer_size) pairs to
        seed from their per-class cache.
        @param reset_cache_per_epoch If True, clear every cache at the
        start of each epoch; if False, caches persist across epochs."""
        self._require_configured()
        X = to_numpy(X, np.float32)
        Y = to_numpy(Y, np.float32)
        labels = to_numpy(labels, np.int32)

        prior_lr = self._learning_rate  # restored below so the decay doesn't outlive the call
        if initial_lr is None:
            if self._learning_rate is None:
                raise RuntimeError("Learning rate has not been configured.")
            initial_lr = self._learning_rate

        console = Console()
        bsz = self.batch_size

        batcher = dy.StreamAlignedBatcher(
            X,
            Y,
            labels,
            X.shape[1],
            Y.shape[1],
            num_classes,
            per_class,
            42,
        )

        n_batches = batcher.num_batches_per_epoch()

        layer_names = ", ".join(
            f"L{idx}({sz})" for idx, sz in cache_layers
        )

        console.print(
            f"\n[bold cyan]Training I_avg[/bold cyan] "
            f"[dim]|[/dim] {epochs} epochs "
            f"[dim]|[/dim] {steps} inference steps "
            f"[dim]|[/dim] {n_batches} batches/epoch "
            f"[dim]|[/dim] caching: {layer_names}\n"
        )

        progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=40, style="blue", complete_style="cyan"),
            MofNCompleteColumn(),
            TextColumn("[dim]•[/dim]"),
            TimeElapsedColumn(),
            TextColumn("[dim]•[/dim]"),
            TimeRemainingColumn(),
            TextColumn("[magenta]{task.fields[stats]}"),
            console=console,
        )

        caches: dict[
            int, dict[int, npt.NDArray[np.float32]]
        ] = {
            idx: {} for idx, _ in cache_layers
        }

        with progress:
            epoch_task = progress.add_task(
                "[bold]",
                total=epochs,
                stats="",
            )
            batch_task = progress.add_task(
                "  Batches",
                total=n_batches,
                stats="",
            )

            for epoch in range(epochs):
                if reset_cache_per_epoch:
                    for cache in caches.values():
                        cache.clear()

                current_lr = initial_lr * (decay_rate ** epoch)
                self.set_learning_rate(current_lr)

                epoch_energy = 0.0
                progress.reset(batch_task, total=n_batches)

                for b in range(n_batches):
                    X_batch, Y_batch, _ = batcher.get_batch()

                    self.reset_state()

                    # Seed every requested cache layer independently.
                    for layer_idx, layer_size in cache_layers:
                        cache = caches[layer_idx]

                        if cache:
                            init_beliefs = np.zeros(
                                (bsz, layer_size),
                                dtype=np.float32,
                            )

                            for c in range(num_classes):
                                if c in cache:
                                    init_beliefs[
                                        c * per_class:(c + 1) * per_class
                                    ] = cache[c]

                            layer = self.layers[layer_idx]
                            np.copyto(layer.beliefs, init_beliefs)

                    self.clamp_input(X_batch.flatten())
                    self[-1].clamp_state(Y_batch.flatten())

                    energy = 0.0

                    for _ in range(steps):
                        energy += self.calculate_state(True)
                        self.update_state()

                    self.update_weights()
                    self.update_precision()

                    # Capture newly settled beliefs.
                    for layer_idx, layer_size in cache_layers:
                        settled = np.array(
                            self.layers[layer_idx].beliefs,
                            copy=False,
                        ).reshape(bsz, layer_size)

                        for c in range(num_classes):
                            caches[layer_idx][c] = (
                                settled[
                                    c * per_class:(c + 1) * per_class
                                ]
                                .mean(axis=0, dtype=np.float32)
                                .astype(np.float32, copy=False)
                            )

                    self[-1].unclamp_state()

                    epoch_energy += energy
                    avg_so_far = epoch_energy / (b + 1)

                    progress.update(
                        batch_task,
                        advance=1,
                        stats=(
                            f"lr={current_lr:.5f}  "
                            f"energy={energy:8.2f}  "
                            f"avg={avg_so_far:8.2f}"
                        ),
                    )

                progress.update(
                    epoch_task,
                    advance=1,
                    stats=(
                        f"epoch {epoch + 1} avg energy = "
                        f"{epoch_energy / n_batches:.4f}"
                    ),
                )

        if prior_lr is not None:
            self.set_learning_rate(prior_lr)

        console.print(
            "\n[bold green]✓ I_avg Training complete.[/bold green]\n"
        )

        return self

    def load(self, path: str) -> bool:
        """Load weights from a model file written by `save`."""
        self._require_configured()
        return super().load(as_path(path))
