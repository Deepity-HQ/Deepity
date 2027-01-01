"""Internal helpers shared across the PCN wrapper classes; not part of
the public API."""

import warnings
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


def _with_conv_sink(architecture, input_shape, name: str):
    """Checks every convolution's output size and returns the architecture ending in the output
    layer Convolution(0, 1, 1) that holds the network's predictions, adding it if the user left it out."""
    from .layer import Convolution

    _, height, width = input_shape
    count = 0

    for layer in architecture:
        if not isinstance(layer, Convolution):
            continue

        if layer.out_channels == 0:
            return architecture

        count += 1
        height = (height + 2 * layer.pad_h - layer.kernel_h) // layer.stride_h + 1
        width = (width + 2 * layer.pad_w - layer.kernel_w) // layer.stride_w + 1

        if height < 1 or width < 1:
            raise ValueError(
                f"{name}: convolution {count} (kernel {layer.kernel_h}x{layer.kernel_w}, stride "
                f"{layer.stride_h}x{layer.stride_w}, padding {layer.pad_h}x{layer.pad_w}) is larger than "
                f"its input, so the output would be empty."
            )

    return (*architecture, Convolution(0, 1, 1))


def _resolve_steps(inference_steps: int, steps: Optional[int]) -> int:
    """Maps the old `steps=` keyword of fit() onto `inference_steps`."""
    if steps is None:
        return inference_steps
    warnings.warn("fit(steps=...) is deprecated, use inference_steps=...", DeprecationWarning, stacklevel=3)
    return steps


def _fit_with_progress(
    net,
    X: npt.NDArray[np.float32],
    Y: npt.NDArray[np.float32],
    epochs: int,
    steps: int,
    initial_lr: float,
    decay_rate: float = 1.0,
    shuffle: bool = True,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> None:
    """
    Shared training-loop implementation used by PCN classes.

    Delegates individual batches to the network's train_step() method. Shuffling uses its own
    generator (seeded by `seed`), so the global numpy RNG is neither read nor advanced.
    """

    console = Console(quiet=not verbose)
    rng = np.random.default_rng(seed)

    n = len(X)
    bsz = net.batch_size

    if n == 0:
        raise ValueError("Training data cannot be empty.")

    if len(Y) != n:
        raise ValueError(f"X has {n} samples but Y has {len(Y)}.")

    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}.")

    if n % bsz != 0:
        raise ValueError(
            f"Number of samples ({n}) must be divisible by "
            f"batch_size ({bsz})."
        )

    n_batches = n // bsz
    prior_lr = getattr(net, "_learning_rate", None)  # fit() must not leave the decayed rate behind

    console.print(
        f"\n[bold cyan]Training[/bold cyan] [dim]|[/dim] {epochs} epochs "
        f"[dim]|[/dim] {steps} inference steps [dim]|[/dim] "
        f"{n_batches} batches/epoch (batch_size={bsz})\n"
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

    try:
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
                current_lr = initial_lr * (decay_rate ** epoch)
                if epoch == 0 or decay_rate != 1.0:  # a changed rate makes a GPU network re-record its graph
                    net.set_learning_rate(current_lr)

                indices = rng.permutation(n) if shuffle else np.arange(n)

                epoch_energy = 0.0

                progress.reset(
                    batch_task,
                    total=n_batches,
                )

                for b in range(n_batches):
                    start = b * bsz
                    end = start + bsz

                    X_batch = X[indices[start:end]]
                    Y_batch = Y[indices[start:end]]

                    energy = net.train_step(
                        X_batch,
                        Y_batch,
                        steps,
                    )

                    epoch_energy += energy or 0.0
                    avg_so_far = epoch_energy / (b + 1)

                    progress.update(
                        batch_task,
                        advance=1,
                        stats=(
                            f"lr={current_lr:.5f}  "
                            + (f"energy={energy:8.2f}  avg={avg_so_far:8.2f}" if energy is not None else "")
                        ),
                    )

                progress.update(
                    epoch_task,
                    advance=1,
                    stats=(
                        f"epoch {epoch + 1}"
                        + (f" avg energy = {epoch_energy / n_batches:.4f}" if energy is not None else "")
                    ),
                )
    finally:
        if prior_lr is not None and net._learning_rate != prior_lr:
            net.set_learning_rate(prior_lr)

    console.print(
        "\n[bold green]✓ Training complete.[/bold green]\n"
    )
