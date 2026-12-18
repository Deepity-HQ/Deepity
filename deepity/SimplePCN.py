from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from ._backend import dy
from ._serialization import ModelFileMixin
from ._interop import InputArray, to_numpy
from .layer import Layer, Linear, Activation
from .utils import _fit_with_progress, _resolve_steps


class SimplePCN(ModelFileMixin, dy.SimplePCNetwork):
    """
    A Sequential Predictive Coding Network using synchronous settling dynamics.

    Networks are defined declaratively using Linear layers and activation
    functions, then configured before training.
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
        # dy.SimplePCNetwork (the C++ base class) exposes `batch_size` as
        # a READ-ONLY property (def_prop_ro, no setter at all). Assigning
        # `self.batch_size = ...` fails unconditionally with
        # "property of 'SimplePCN' object has no setter", regardless of
        # whether it happens before or after super().__init__(), a
        # read-only property simply has no setter to call, ever. Use a
        # local variable instead; self.batch_size becomes valid and
        # correct automatically once super().__init__() actually
        # constructs the underlying C++ object.
        resolved_batch_size = (
            dy.auto_batch_size()
            if batch_size is None
            else batch_size
        )

        self._configured = False
        self._learning_rate = 1e-4
        self._inference_rate = 1e-4
        self._lambda = 0.0001
        self._optimizer = "SGD"

        self._validate_architecture()

        # The backend must currently be initialized during construction.
        # Keep this here until the C++/pybind11 lifecycle is changed to allow
        # deferred initialization from configure().
        super().__init__(resolved_batch_size, self.device)  # pyright: ignore[reportCallIssue]

    def _validate_architecture(self) -> None:
        """Validate the declarative network architecture."""

        if not self.architecture:
            raise ValueError("Network architecture cannot be empty.")

        if not isinstance(self.architecture[0], Linear):
            raise ValueError(
                "Network architecture must begin with a Linear layer."
            )

        if not isinstance(self.architecture[-1], (Linear, Activation)):
            raise ValueError(
                "Network architecture must end with a Linear or Activation layer."
            )

        previous_linear = self.architecture[0]

        for component in self.architecture[1:]:
            if isinstance(component, Linear):
                if component.in_n != previous_linear.out_n:
                    raise ValueError(
                        f"Dimension mismatch between Linear layers: "
                        f"{previous_linear.out_n} -> {component.in_n}."
                    )

                previous_linear = component

            elif isinstance(component, Activation):
                pass

            else:
                raise TypeError(
                    f"Unsupported architecture component: "
                    f"{type(component).__name__}."
                )

    def _build_backend(self) -> None:
        """
        Translate the declarative architecture into backend PC layers.

        Each Linear layer becomes a backend layer. If an Activation follows
        it, that activation is attached to the backend layer. A final
        terminal (sink) layer is appended so that the network's last layer
        holds the OUTPUT dimension's beliefs, not the last Linear's input
        dimension. See DKPPCN._build_backend() for the same pattern.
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

        # The architecture may end with a trailing Activation (decorating
        # the last Linear's output), so find that last Linear explicitly
        # rather than assuming self.architecture[-1] is one -- same
        # pattern as DKPPCN._terminal_size().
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
        learning_rate: float = 1e-4,
        inference_rate: float = 1e-4,
        lmbda: float = 0.0001,
        optimizer: str = "SGD",
        seed: Optional[int] = None,
        dist: str = "normal",
        center_weights: bool = False,
        use_cross_entropy: bool = False,
    ) -> "SimplePCN":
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

        seed:
            Optional seed for weight randomization, for reproducible
            runs. None (the default) uses a nondeterministic seed.

        dist:
            Distribution for W's init, e.g. "normal(0,1)" or
            "uniform(-0.3,0.3)". The default "normal" has no "(a,b)"
            and so deliberately falls back to each layer's own
            existing default (see RandomizeWeights()).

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
            super().randomize_weights(seed, dist)

        self._configured = True
        self.set_center_weights(center_weights)
        self.set_use_cross_entropy(use_cross_entropy)

        return self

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

    def set_learning_rate(self, lr: float) -> None:
        """Set the learning rate on every layer."""
        self._require_configured()

        self._learning_rate = lr

        for layer in self.layers:
            layer.set_learning_rate(lr)
        self.invalidate_captured_graphs()

    def set_inference_rate(self, ir: float) -> None:
        """Set the inference/settling rate on every layer."""
        self._require_configured()

        self._inference_rate = ir

        for layer in self.layers:
            layer.set_inference_rate(ir)
        self.invalidate_captured_graphs()

    def set_optimizer(self, optimizer: str) -> None:
        """Set the optimizer used for the forward weights: SGD, ADAM, or ADAMW."""
        self._require_configured()

        self._optimizer = optimizer.upper()
        super().set_optimizer(self._optimizer)

    def compile(self) -> None:
        """Allocate backend buffers for the network built by
        _build_backend(). Called automatically by configure()."""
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
        """Run one training step on a single batch, settling for
        `steps` iterations before updating weights.
        @return The energy of the last settling step, before the weight update."""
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
    ) -> "SimplePCN":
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

    def set_mu_cache_threshold(self, threshold: float) -> None:
        """
        Set the mu-cache staleness threshold on every layer.

        -1 disables caching.
         0 enables exact clamped-only caching.
        >0 extends caching to unclamped layers as an approximation.
        """
        self._require_configured()

        for layer in self.layers:
            layer.set_mu_cache_threshold(threshold)
        self.invalidate_captured_graphs()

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
    ) -> "SimplePCN":
        """
        Specialized training loop using Class-Average Caching (I_avg).

        Each requested hidden layer receives its own independent per-class
        cache. The terminal layer should not be included in cache_layers.
        """
        self._require_configured()
        X = to_numpy(X, np.float32)
        Y = to_numpy(Y, np.float32)
        labels = to_numpy(labels, np.int32)

        prior_lr = self._learning_rate  # restored below so the decay doesn't outlive the call
        if initial_lr is None:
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
            f"L{idx}({size})"
            for idx, size in cache_layers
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
            BarColumn(
                bar_width=40,
                style="blue",
                complete_style="cyan",
            ),
            MofNCompleteColumn(),
            TextColumn("[dim]•[/dim]"),
            TimeElapsedColumn(),
            TextColumn("[dim]•[/dim]"),
            TimeRemainingColumn(),
            TextColumn("[magenta]{task.fields[stats]}"),
            console=console,
        )

        caches: dict[
            int,
            dict[int, npt.NDArray[np.float32]],
        ] = {
            idx: {}
            for idx, _ in cache_layers
        }

        with progress:
            epoch_task = progress.add_task(
                "[bold]Epochs",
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

                    # Seed each cached layer independently.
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
                            np.copyto(
                                layer.beliefs,
                                init_beliefs,
                            )

                    self.clamp_input(X_batch.flatten())
                    self[-1].clamp_state(Y_batch.flatten())

                    energy = 0.0

                    for _ in range(steps):
                        energy += self.calculate_state(True)
                        self.update_state()

                    self.update_weights()

                    # Update each cache independently using the newly
                    # settled beliefs.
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
                                .mean(
                                    axis=0,
                                    dtype=np.float32,
                                )
                                .astype(
                                    np.float32,
                                    copy=False,
                                )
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

        self.set_learning_rate(prior_lr)

        console.print(
            "\n[bold green]✓ I_avg Training complete.[/bold green]\n"
        )

        return self