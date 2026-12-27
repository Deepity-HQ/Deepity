from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._backend import dy
from ._interop import InputArray, is_cuda_array, to_cuda_capsule, to_numpy
from ._serialization import as_path
from ._serialization import build_metadata, for_inference_metadata, read_training_state, shard_bytes, training_metadata
from .layer import Activation, Layer, Linear
from .utils import _fit_with_progress, _resolve_steps


_IMPL_BY_DTYPE = {
    "float32": (dy.FullPCNetwork_f32, np.float32),
    "float64": (dy.FullPCNetwork_f64, np.float64),
    # Quantized storage types: Python always speaks float32 here (the
    # bound layer's wire type is its AccumT, not its lossy storage type
    # T -- see BindFullPCLayerT/BindFullPCNetworkT's own comments in
    # bindings/LayerBindings.cpp). The 4-bit encode/decode round trip
    # happens transparently inside C++ on every array in/out.
    "fp4_e2m1": (dy.FullPCNetwork_fp4_e2m1, np.float32),
    "posit4_0": (dy.FullPCNetwork_posit4_0, np.float32),
    "posit4_1": (dy.FullPCNetwork_posit4_1, np.float32),
    "posit4_2": (dy.FullPCNetwork_posit4_2, np.float32),
}


class FullPCN:
    """
    The "everything" Predictive Coding Network: every PC mechanism this
    library implements, bolted onto one class as independently toggleable
    extras, each OFF by default so a plain FullPCN reproduces DKPPCN
    (DirectKPPCNetwork) exactly.

    DKP direct feedback (Psi) is always active, same as DKPPCN, so
    inference_steps=1 is a reasonable default operating point even before
    any extra is enabled. The extras, each a configure() keyword:

        use_mu_pc_scaling:
            muPC's full Table 1 parameterization (per-layer forward scale
            `a` plus unit-variance weight init), replacing plain PC's
            fan-scaled init. Must be decided at configure() time: `a` is
            computed from the full, now-known architecture and baked in
            by compile(), so toggling it later has no effect. See
            Innocenti et al., https://arxiv.org/abs/2505.13124.

        use_residual_connections:
            Adds a skip connection (mu += z, after activation) on every
            middle hidden layer. Requires matching width between a
            layer's input and output; compile() raises ValueError
            otherwise. Also compile()-time-only, like use_mu_pc_scaling.

        use_ipc:
            Incremental PC: weights update every settling step instead
            of once at the end. Safe to toggle any time after configure().
            See Salvatori et al., https://arxiv.org/abs/2212.00720.

        use_epc:
            Error-based PC: each settling step becomes one full
            forward+backward sweep through every hidden layer (the exact
            PC gradient via reverse-mode AD), instead of the usual
            one-hop local message -- orders of magnitude fewer settling
            steps on deep networks, at a higher per-step cost. Safe to
            toggle any time after configure(). See Goemaere et al.,
            https://arxiv.org/abs/2505.20137.

        use_momentum / momentum_beta:
            EMA-smooths the settling update direction before applying it
            to z, instead of applying it directly. Safe to toggle any
            time after configure().

        use_cross_entropy:
            Softmax cross-entropy energy on the terminal layer only
            (plain Gaussian energy everywhere else). Safe to toggle any
            time after configure().

        use_bpc / bpc_alpha_gen / bpc_alpha_disc / bpc_input_activation:
            Bidirectional PC: every layer also learns top-down weights
            that predict its own state from the layer above, so one
            network classifies (image in, label out) and generates
            (label in, image out, see generate()). Replaces DKP's direct
            feedback, and wants more settling steps (about 8 to train,
            100 to predict). Compile()-time only; CPU, float32/float64
            only; cannot combine with muPC scaling, residual connections,
            ePC or cross-entropy. See Oliviers, Tang & Bogacz,
            https://arxiv.org/abs/2505.23415.

    use_mu_pc_scaling, use_residual_connections and use_bpc are
    compile()-time decisions: set them via configure(), not afterwards.
    The other four extras are read fresh every settling step and can be
    flipped at any point via their own set_use_*() method, except that
    use_momentum and use_epc can only be switched ON if they were on at
    configure(), as can the ADAM/ADAMW optimizers: their buffers are only
    allocated for features that are on, and a late enable raises RuntimeError.

    dtype selects which templated C++ backend (FullPCNetworkT<T>) this
    instance wraps: "float32" (the default, every existing caller's
    behavior unchanged), "float64" for genuine double precision, or one
    of the quantized storage types ("fp4_e2m1", "posit4_0", "posit4_1",
    "posit4_2"). FullPCN itself no longer subclasses the bound C++
    network type -- there's no longer one single bound type to subclass
    once there's a distinct one per dtype -- so it holds the chosen
    instance as self._impl and forwards to it, either through an
    explicit wrapper method below or (for anything not explicitly
    wrapped) via __getattr__.

    device="cuda" is the one exception to the dtype dispatch above:
    it constructs the legacy, non-templated FullPCNetwork instead of
    FullPCNetworkT<float>, and requires dtype="float32" (its only
    precision).
    """

    def __init__(
        self,
        *architecture: Layer | Activation,
        batch_size: Optional[int] = None,
        device: str = "cpu",
        dtype: str = "float32",
    ) -> None:
        resolved_batch_size = (
            dy.auto_batch_size()
            if batch_size is None
            else batch_size
        )

        if dtype not in _IMPL_BY_DTYPE:
            raise ValueError(
                f"Unsupported dtype {dtype!r}, expected one of {sorted(_IMPL_BY_DTYPE)}."
            )

        self.architecture = architecture
        self.device = device
        self.dtype = dtype
        self._np_dtype = _IMPL_BY_DTYPE[dtype][1]

        self._configured = False
        self._learning_rate: float = 1e-6
        self._inference_rate: float = 0.1
        self._feedback_rate: float = 1e-4
        self._lambda: float = 1e-2
        self._optimizer: str = "SGD"
        self._psi_optimizer: str = "SGD"
        self._flags: dict = {}
        self.default_inference_steps: int = 1
        self.card: Optional[dict] = None

        self._validate_architecture()

        if device == "cuda":
            if dtype != "float32":
                raise ValueError(
                    f"device='cuda' only supports dtype='float32', got dtype={dtype!r}. "
                    "Use dtype='float32' for CUDA training, or device='cpu' for other dtypes."
                )
            impl_cls = dy.FullPCNetwork
        else:
            impl_cls = _IMPL_BY_DTYPE[dtype][0]

        self._impl = impl_cls(resolved_batch_size, device)

    def __getattr__(self, name: str):
        # Reached only for attributes not found on FullPCN itself (every
        # explicitly wrapped method/property above takes precedence) --
        # forwards anything else (e.g. batch_size) straight to the
        # underlying bound network.
        if name == "_impl" or name.startswith("__"):  # not built yet (copy, pickle): don't recurse
            raise AttributeError(name)
        return getattr(self._impl, name)

    def _validate_architecture(self) -> None:
        if not self.architecture:
            raise ValueError("FullPCN requires at least one layer.")

        if not isinstance(self.architecture[0], Linear):
            raise TypeError("Architecture must begin with a Linear layer.")

        if not isinstance(self.architecture[-1], Linear) and not isinstance(
            self.architecture[-1], Activation
        ):
            raise TypeError(
                "Network architecture must end with a Linear or Activation layer."
            )

        previous_linear = None

        for layer in self.architecture:
            if isinstance(layer, Linear):
                if previous_linear is not None:
                    if previous_linear.out_n != layer.in_n:
                        raise ValueError(
                            "Layer dimensions do not match: "
                            f"{previous_linear.out_n} != {layer.in_n}."
                        )

                previous_linear = layer

            elif isinstance(layer, Activation):
                if previous_linear is None:
                    raise ValueError(
                        "An activation cannot appear before the first Linear layer."
                    )

            else:
                raise TypeError(
                    f"Unsupported architecture element: {type(layer).__name__}."
                )

    def _build_backend(self) -> None:
        terminal_size = self._terminal_size()

        for i, layer in enumerate(self.architecture):
            if not isinstance(layer, Linear):
                continue

            if (
                i + 1 < len(self.architecture)
                and isinstance(self.architecture[i + 1], Activation)
            ):
                activation = self.architecture[i + 1].to_string()
            else:
                activation = "linear"

            activation_deriv = "d" + activation

            self._impl.add_layer(
                layer.in_n,
                layer.out_n,
                terminal_size,
                lr=self._learning_rate,
                ir=self._inference_rate,
                fl=self._feedback_rate,
                lmbda=self._lambda,
                activation=activation,
                activation_deriv=activation_deriv,
            )

        self._impl.add_layer(
            terminal_size,
            0,
            terminal_size,
            lr=self._learning_rate,
            ir=self._inference_rate,
            fl=self._feedback_rate,
            lmbda=self._lambda,
            activation="linear",
            activation_deriv="dlinear",
        )

    def _terminal_size(self) -> int:
        for layer in reversed(self.architecture):
            if isinstance(layer, Linear):
                return layer.out_n

        raise RuntimeError("No terminal Linear layer found.")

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
        use_bpc: bool = False,
        bpc_alpha_gen: float = 0.01,
        bpc_alpha_disc: float = 1.0,
        bpc_input_activation: str = "tanh",
        seed: Optional[int] = None,
        dist: str = "normal",
        center_weights: bool = False,
        feedback_through_optimizer: bool = False,
    ) -> "FullPCN":
        """
        Configure and initialize the network.

        Parameters
        ----------
        learning_rate:
            Learning rate for the forward weights W.

        inference_rate:
            Inference/settling rate.

        feedback_rate:
            Learning rate for the direct feedback weights Psi.

        lmbda:
            Regularization parameter.

        optimizer:
            Optimizer used for W.

        psi_optimizer:
            Independent optimizer used for Psi.

        use_mu_pc_scaling, use_residual_connections, use_ipc, use_epc,
        use_momentum, momentum_beta, use_cross_entropy:
            See the class docstring; every extra is OFF by default.

        use_bpc:
            Bidirectional PC, see the class docstring.

        bpc_alpha_gen, bpc_alpha_disc:
            Weights on the top-down and bottom-up errors. The top-down
            errors are larger, so alpha_gen is usually much smaller.

        bpc_input_activation:
            Activation of the top-down prediction of the input layer:
            "tanh" for data in [-1, 1], "linear" for unbounded data.

        seed:
            Optional seed for weight randomization, for reproducible
            runs. None (the default) uses a nondeterministic seed.

        dist:
            Distribution for W's init, e.g. "normal(0,1)" or
            "uniform(-0.3,0.3)". The default "normal" has no "(a,b)"
            and so deliberately falls back to each layer's own
            existing muPC-aware default (see RandomizeWeights()).

        center_weights:
            Re-center each layer's W rows after every weight update.

        feedback_through_optimizer:
            Experimental. By default the hidden layers' W takes a plain SGD step at feedback_rate from the
            direct-feedback error, whatever `optimizer` is, and their biases never train. When on, that error
            goes through the configured optimizer at learning_rate and trains the biases too, and
            feedback_rate drives Psi only. CPU only, and not combinable with use_ipc.
        """
        if not self._configured and len(self.layers):  # a failed first attempt leaves its layers behind
            raise RuntimeError("configure() failed part-way earlier. Build a new network.")
        if self._configured:  # reconfigure: keep the layers and weights, apply the new settings
            baked = {"use_mu_pc_scaling": use_mu_pc_scaling, "use_residual_connections": use_residual_connections,
                     "use_bpc": use_bpc, "bpc_alpha_gen": bpc_alpha_gen, "bpc_alpha_disc": bpc_alpha_disc,
                     "bpc_input_activation": bpc_input_activation}
            changed = [k for k, v in baked.items() if self._flags.get(k) != v and (use_bpc or self._flags.get("use_bpc") or not k.startswith(("bpc_",)))]
            if changed:
                raise ValueError(f"configure() cannot change {', '.join(changed)} on a built network: it is baked in at compile time. Build a new network.")
            new = dict(
                learning_rate=learning_rate, feedback_rate=feedback_rate, inference_rate=inference_rate, lmbda=lmbda,
                optimizer=optimizer, psi_optimizer=psi_optimizer, use_ipc=use_ipc, use_epc=use_epc,
                use_momentum=use_momentum, momentum_beta=momentum_beta, use_cross_entropy=use_cross_entropy,
                center_weights=center_weights,
            )
            old = dict(
                learning_rate=self._learning_rate, feedback_rate=self._feedback_rate,
                inference_rate=self._inference_rate, lmbda=self._lambda, optimizer=self._optimizer,
                psi_optimizer=self._psi_optimizer, use_ipc=self._flags["use_ipc"], use_epc=self._flags["use_epc"],
                use_momentum=self._flags["use_momentum"], momentum_beta=self._flags["momentum_beta"],
                use_cross_entropy=self._flags["use_cross_entropy"], center_weights=self._flags["center_weights"],
            )
            try:
                self._apply_settings(new)
                self._set_feedback_through_optimizer(feedback_through_optimizer)
            except Exception:
                self._apply_settings(old)  # a setting this build cannot take (e.g. ADAM on an SGD build): undo the rest
                raise
            return self
        if use_bpc:
            if self.device != "cpu" or self.dtype not in ("float32", "float64"):
                raise ValueError("use_bpc supports device='cpu' with dtype 'float32' or 'float64' only.")
            if use_mu_pc_scaling or use_residual_connections or use_epc or use_cross_entropy:
                raise ValueError(
                    "use_bpc cannot combine with use_mu_pc_scaling, use_residual_connections, use_epc or use_cross_entropy."
                )

        if feedback_through_optimizer and (self.device != "cpu" or use_ipc):
            raise ValueError("feedback_through_optimizer needs device='cpu' and use_ipc=False.")

        self._learning_rate = learning_rate
        self._inference_rate = inference_rate
        self._feedback_rate = feedback_rate
        self._lambda = lmbda
        self._optimizer = optimizer
        self._psi_optimizer = psi_optimizer

        self._build_backend()

        # use_mu_pc_scaling/use_residual_connections must be set before
        # compile() (their effect is baked in there); the other toggles
        # loop over self.layers immediately, so they also need
        # _build_backend() to have already run. Setting all of them here,
        # right before compile(), satisfies both requirements at once.
        # Calling super() directly (not self.set_use_*()): those wrappers
        # guard on _require_configured(), which isn't true yet this early
        # in configure() itself.
        self._impl.set_use_mu_pc_scaling(use_mu_pc_scaling)
        self._impl.set_use_residual_connections(use_residual_connections)
        if use_bpc:
            self._impl.set_use_bidirectional(True, bpc_alpha_gen, bpc_alpha_disc, bpc_input_activation)
        self._impl.set_use_ipc(use_ipc)
        self._impl.set_use_epc(use_epc)
        self._impl.set_use_momentum(use_momentum, momentum_beta)
        self._impl.set_use_cross_entropy(use_cross_entropy)

        self._impl.set_optimizer(optimizer)
        self._impl.set_psi_optimizer(psi_optimizer)

        self.compile()
        if not getattr(self, "_defer_randomize", False):  # set by dp.load, which overwrites every weight
            self.randomize_weights(seed=seed, dist=dist)

        self._flags = {}
        self._set_feedback_through_optimizer(feedback_through_optimizer)  # before _configured: a bad setting leaves no half-built network
        self._configured = True

        self._impl.set_center_weights(center_weights)

        self._flags.update({
            "use_mu_pc_scaling": use_mu_pc_scaling,
            "use_residual_connections": use_residual_connections,
            "use_ipc": use_ipc,
            "use_epc": use_epc,
            "use_momentum": use_momentum,
            "momentum_beta": momentum_beta,
            "use_cross_entropy": use_cross_entropy,
            "use_bpc": use_bpc,
            "bpc_alpha_gen": bpc_alpha_gen,
            "bpc_alpha_disc": bpc_alpha_disc,
            "bpc_input_activation": bpc_input_activation,
            "dist": dist,
            "center_weights": center_weights,
        })

        return self

    def _set_feedback_through_optimizer(self, enabled: bool) -> None:
        """Turn the option on or off. The flag is only stored when on, so existing model files stay as they were."""
        if not hasattr(self._impl, "set_feedback_through_optimizer"):
            if enabled:
                raise ValueError("feedback_through_optimizer is not available on device='cuda' yet.")
            self._flags.pop("feedback_through_optimizer", None)
            return
        self._impl.set_feedback_through_optimizer(enabled)
        if enabled:
            self._flags["feedback_through_optimizer"] = True
        else:
            self._flags.pop("feedback_through_optimizer", None)

    def _require_configured(self) -> None:
        if not self._configured:
            raise RuntimeError(
                "FullPCN has not been configured. "
                "Call net.configure(...) before training or prediction."
            )

    def _require_unconfigured(self, name: str) -> None:
        if self._configured:
            raise RuntimeError(f"{name}() only works before configure(): it is baked in at compile time. Pass it to configure().")

    def set_use_mu_pc_scaling(self, enabled: bool) -> None:
        """
        Enable/disable muPC's Table 1 parameterization. Only takes effect
        if set before compile() (i.e. via configure()'s own kwarg, or
        before a manual compile() call); calling this after the network
        is already configured raises.
        """
        self._require_unconfigured("set_use_mu_pc_scaling")
        self._impl.set_use_mu_pc_scaling(enabled)

    def set_use_residual_connections(self, enabled: bool) -> None:
        """
        Enable/disable residual connections on middle hidden layers. Only
        takes effect if set before compile(), same caveat as
        set_use_mu_pc_scaling().
        """
        self._require_unconfigured("set_use_residual_connections")
        self._impl.set_use_residual_connections(enabled)

    def invalidate_captured_graphs(self) -> None:
        """Makes the next train_step()/predict() record their CUDA graphs again. The setters call it for you.
        No-op on CPU."""
        self._impl.invalidate_captured_graphs()

    def _apply_settings(self, s: dict) -> None:
        self.set_learning_rate(s["learning_rate"])
        self.set_feedback_rate(s["feedback_rate"])
        self.set_inference_rate(s["inference_rate"])
        for layer in self.layers:
            layer.set_lambda(s["lmbda"])
        self._lambda = s["lmbda"]
        self.set_optimizer(s["optimizer"])
        self.set_psi_optimizer(s["psi_optimizer"])
        self.set_use_ipc(s["use_ipc"])
        self.set_use_epc(s["use_epc"])
        self.set_use_momentum(s["use_momentum"], s["momentum_beta"])
        self.set_use_cross_entropy(s["use_cross_entropy"])
        self.set_center_weights(s["center_weights"])

    def set_use_ipc(self, enabled: bool) -> None:
        """Enable/disable incremental PC. Safe to call at any time."""
        self._require_configured()
        self._impl.set_use_ipc(enabled)
        self._flags["use_ipc"] = enabled

    def set_use_epc(self, enabled: bool) -> None:
        """Enable/disable ePC settling. Switching it ON needs it to have been on at configure(): the buffers are
        only allocated then, so a late enable raises RuntimeError. Switching it off is always fine."""
        self._require_configured()
        self._impl.set_use_epc(enabled)
        self._flags["use_epc"] = enabled

    def set_use_momentum(self, enabled: bool, beta: float = 0.9) -> None:
        """Enable/disable momentum settling. Switching it ON needs it to have been on at configure(): the buffers
        are only allocated then, so a late enable raises RuntimeError. Switching it off is always fine."""
        self._require_configured()
        self._impl.set_use_momentum(enabled, beta)
        self._flags.update(use_momentum=enabled, momentum_beta=beta)

    def set_use_cross_entropy(self, enabled: bool) -> None:
        """
        Enable/disable softmax cross-entropy energy on the terminal
        layer. Safe to call at any time.
        """
        self._require_configured()
        self._impl.set_use_cross_entropy(enabled)
        self._flags["use_cross_entropy"] = enabled

    def set_center_weights(self, enabled: bool) -> None:
        """Re-center each layer's W rows after every weight update."""
        self._impl.set_center_weights(enabled)
        self._flags["center_weights"] = enabled

    def set_optimizer(self, optimizer: str) -> None:
        """Set the optimizer used for the forward weights W. ADAM/ADAMW need the optimizer to have been ADAM/ADAMW at
        configure() (their moment buffers are only allocated then), otherwise this raises RuntimeError. SGD is always fine."""
        self._impl.set_optimizer(optimizer)
        self._optimizer = optimizer

    def set_psi_optimizer(self, optimizer: str) -> None:
        """Set the optimizer used for the feedback weights Psi. Same rule as set_optimizer()."""
        self._impl.set_psi_optimizer(optimizer)
        self._psi_optimizer = optimizer

    def set_learning_rate(self, learning_rate: float) -> None:
        """Set the learning rate for the forward weights W."""
        self._impl.set_learning_rate(learning_rate)
        self._learning_rate = learning_rate

    def set_feedback_rate(self, feedback_rate: float) -> None:
        """Set the learning rate for the feedback weights Psi."""
        self._impl.set_feedback_rate(feedback_rate)
        self._feedback_rate = feedback_rate

    def set_inference_rate(self, inference_rate: float) -> None:
        """Set the inference/settling rate on every layer."""
        self._require_configured()

        for layer in self.layers:
            layer.set_inference_rate(inference_rate)

        self._inference_rate = inference_rate

    def compile(self) -> None:
        """Allocate backend buffers for the network built by
        _build_backend(). Called automatically by configure()."""
        self._impl.compile()

    def randomize_weights(self, seed: Optional[int] = None, dist: str = "normal") -> None:
        """Randomize all network weights. `seed` gives a reproducible run;
        `dist` e.g. "normal(0,1)" or "uniform(-0.3,0.3)" (the default
        "normal" has no "(a,b)" and so deliberately falls back to each
        layer's own existing init)."""
        self._impl.randomize_weights(seed, dist)

    def _current_hyperparameters(self) -> dict:
        return {
            "learning_rate": self._learning_rate,
            "inference_rate": self._inference_rate,
            "feedback_rate": self._feedback_rate,
            "lmbda": self._lambda,
            "optimizer": self._optimizer,
            "psi_optimizer": self._psi_optimizer,
            **self._flags,
        }

    def save(self, filepath: str, max_shard_bytes: Optional[int] = None, for_inference: bool = False) -> bool:
        """Write a self-describing model file: weights, architecture, hyperparameters and the
        default settling steps. `deepity.load(filepath)` rebuilds the network from it.
        A path ending in `.safetensors.index.json` writes a sharded model (shards of at most
        `max_shard_bytes`, default 2 GiB) that `deepity.load` opens through the index.
        If `for_inference`, the file leaves out what only training uses (the DKP feedback weights Psi), so it is
        smaller. It loads and predicts identically; a model loaded from it that trains again starts with a fresh Psi.
        Raises on any failure."""
        self._require_configured()

        meta = for_inference_metadata(build_metadata(self, "FullPCN", self._current_hyperparameters(), self.dtype), for_inference)
        return self._impl.save(filepath, meta, shard_bytes(filepath, max_shard_bytes))

    def save_checkpoint(
        self, filepath: str, training_state: Optional[dict] = None, max_shard_bytes: Optional[int] = None
    ) -> bool:
        """Write a training checkpoint: everything `save` writes plus the optimizer state (Adam/AdamW
        moments and step counters), so `deepity.resume(filepath)` continues training exactly.
        `training_state` is any JSON-serializable dict you want back on resume (epoch, global step,
        learning-rate schedule position, RNG state). A `.safetensors.index.json` path shards it as `save`
        does. CPU networks only. Raises on any failure."""
        self._require_configured()

        metadata = {
            **build_metadata(self, "FullPCN", self._current_hyperparameters(), self.dtype),
            **training_metadata(training_state),
        }

        return self._impl.save_checkpoint(filepath, metadata, shard_bytes(filepath, max_shard_bytes))

    def load_checkpoint(self, filepath: str) -> dict:
        """Restore weights and optimizer state from a checkpoint into this already-configured
        network. Returns the `training_state` dict that was saved with it (empty if none)."""
        self._require_configured()

        filepath = as_path(filepath)
        self._impl.load_checkpoint(filepath)

        return read_training_state(filepath)

    def train_step(
        self,
        X: InputArray,
        Y: InputArray,
        inference_steps: int = 1,
    ) -> float:
        """Run one training step on a single batch, settling for
        `inference_steps` iterations before updating weights.
        @return Total settling energy accumulated over the settling steps."""
        self._require_configured()

        if self.device == "cuda" and is_cuda_array(X) and is_cuda_array(Y):
            # X/Y already live on the GPU (e.g. a CUDA torch.Tensor):
            # hand their raw device pointers straight to the backend
            # instead of a host round trip. to_cuda_capsule() is what
            # makes this safe -- it synchronizes each tensor against
            # this network's own stream before returning.
            stream_ptr = self._impl.stream_handle
            return self._impl._train_step_device(
                to_cuda_capsule(X, stream_ptr),
                to_cuda_capsule(Y, stream_ptr),
                inference_steps,
            )

        return self._impl.train_step(
            to_numpy(X, self._np_dtype).flatten(),
            to_numpy(Y, self._np_dtype).flatten(),
            inference_steps,
        )

    def predict(
        self,
        X: InputArray,
        inference_steps: Optional[int] = None,
    ) -> npt.NDArray[np.float32]:
        """Run inference on `X` (default steps: the model's `default_inference_steps`, which a
        loaded model file sets). Without bPC this is one forward pass and `inference_steps` has
        no effect, because the forward projection leaves every error at zero.
        @return The terminal layer's beliefs."""
        self._require_configured()

        if inference_steps is None:
            inference_steps = self.default_inference_steps

        if self.device == "cuda" and is_cuda_array(X):
            stream_ptr = self._impl.stream_handle
            return np.asarray(
                self._impl._predict_device(
                    to_cuda_capsule(X, stream_ptr),
                    inference_steps,
                )
            )

        return np.asarray(
            self._impl.predict(
                to_numpy(X, self._np_dtype).flatten(),
                inference_steps,
            )
        )

    def generate(
        self,
        Y: InputArray,
        inference_steps: int = 100,
    ) -> npt.NDArray[np.float32]:
        """Bidirectional PC only: clamp the output layer to `Y` (for example one-hot labels), leave
        the input layer free, and settle for `inference_steps` iterations.
        @return The input layer's beliefs, one generated sample per row of `Y`."""
        self._require_configured()

        if not self._flags.get("use_bpc"):
            raise RuntimeError("generate() needs a network configured with use_bpc=True.")

        return np.asarray(self._impl.generate(to_numpy(Y, self._np_dtype).flatten(), inference_steps))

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
    ) -> "FullPCN":
        """Train the network for multiple epochs."""
        self._require_configured()

        if initial_lr is None:
            initial_lr = self._learning_rate

        inference_steps = _resolve_steps(inference_steps, steps)
        _fit_with_progress(
            self,
            to_numpy(X, self._np_dtype),
            to_numpy(Y, self._np_dtype),
            epochs,
            inference_steps,
            initial_lr,  # type: ignore
            decay_rate,
            shuffle,
            seed,
            verbose,
        )

        return self
