"""Build a predictive-coding network from objects, then compile it to a GraphModel.

    g = Graph(inference_rate=0.1)
    x = g.input(2)
    h = g.hidden(16, "tanh")
    y = g.output(1, loss="mse")
    g.connect(x, h)
    g.connect(h, y)
    model = g.compile(batch_size=4, optimizer=SGD(lr=0.1))
    model.train_step(X, Y, inference_steps=20)

The spec dict the engine reads is an output of this module (`Graph.to_spec`), never something to write.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ._backend import dy

ACTIVATIONS = ("linear", "relu", "tanh", "sigmoid", "gelu", "hard_tanh")


@dataclass(frozen=True)
class SGD:
    """Plain gradient descent with optional weight decay."""

    lr: float = 1e-2
    decay: float = 0.0
    kind = "sgd"


@dataclass(frozen=True)
class Adam(SGD):
    """Adam. Decay is an L2 term on the gradient."""

    kind = "adam"


@dataclass(frozen=True)
class AdamW(SGD):
    """Adam with decoupled weight decay."""

    kind = "adamw"


@dataclass(eq=False)
class State:
    """A belief the network holds. Made by `Graph.input`, `Graph.hidden` and `Graph.output`, not directly."""

    name: str
    width: int
    role: str
    act: str = "linear"
    loss: str = "mse"
    precision_rate: Optional[float] = None
    precision_order: str = "after_weights"
    pool: Optional[tuple] = None
    belief_act: bool = False


@dataclass(eq=False)
class Edge:
    """A prediction of `dst` from `src`. Made by `Graph.connect` and `Graph.conv`."""

    src: State
    dst: State
    residual: bool = False
    conv: Optional[dict] = None
    scale: float = 1.0
    random_feedback: bool = False


def _pair(value) -> tuple:
    return (value, value) if isinstance(value, int) else tuple(value)


def _check_act(act: str) -> str:
    if act not in ACTIVATIONS:
        raise ValueError(f"unknown activation '{act}' (use one of {', '.join(ACTIVATIONS)})")
    return act


class Graph:
    """A set of states joined by edges.

    Args:
        inference_rate: step size of the settling loop.
        ipc: update the weights during settling (incremental PC). Cannot be combined with `epc`.
        epc: error-based PC. Cannot be combined with `ipc`.
    """

    def __init__(self, inference_rate: float = 0.1, *, ipc: bool = False, epc: bool = False):
        if ipc and epc:
            raise ValueError("ipc and epc cannot both be on")
        self.inference_rate, self.ipc, self.epc = inference_rate, ipc, epc
        self.states: list[State] = []
        self.edges: list[Edge] = []
        self._feedback: Optional[dict] = None
        self._momentum: Optional[float] = None
        self._center = False
        self._zero_start = False
        self._stale_update = False
        self._fresh_errors = False
        self._energy = False
        self._unit_init = False

    def input(self, width: int) -> State:
        """The state that holds the data. A graph has exactly one, and it must be made first."""
        if self.states:
            raise ValueError("the input must be the first state of the graph")
        return self._add(State("x", width, "input"))

    def hidden(self, width: int, act: str = "tanh", *, precision: Optional[float] = None,
               precision_order: str = "after_weights", belief_act: bool = False) -> State:
        """A hidden state. `precision` is the learning rate of a learned per-unit error weight (None means off).

        By default `act` is applied to the prediction into the state. With `belief_act=True` it is applied to the
        belief instead: edges out of the state read `act(z)`, and the prediction into it is linear.
        """
        self._need_input()
        s = State(f"h{len(self.states)}", width, "hidden", _check_act(act), precision_rate=precision,
                  precision_order=precision_order, belief_act=belief_act)
        return self._add(s)

    def output(self, width: int, act: str = "linear", *, loss: str = "mse") -> State:
        """The state that holds the target. It must be made last, and `loss` is `mse` or `ce`."""
        self._need_input()
        if any(s.role == "terminal" for s in self.states):
            raise ValueError("a graph has exactly one output")
        if loss not in ("mse", "ce"):
            raise ValueError(f"unknown loss '{loss}' (use mse or ce)")
        return self._add(State("y", width, "terminal", _check_act(act), loss))

    def connect(self, src: State, dst: State, *, residual: bool = False, scale: float = 1.0,
                random_feedback: bool = False) -> Edge:
        """A dense edge: `dst` is predicted from `src` by a weight matrix and a bias.

        `scale` multiplies the weight product (`act(scale * W src + b)`). `mu_pc()` sets it for a whole chain.
        `random_feedback` sends the error back through a fixed random matrix instead of W^T (feedback alignment);
        nothing ever updates that matrix.
        """
        if random_feedback and (residual or scale != 1.0):
            raise ValueError("random feedback does not combine with a residual edge or a scale")
        if residual and src.width != dst.width:
            raise ValueError(f"a residual edge needs equal widths, got {src.width} and {dst.width}")
        if scale <= 0:
            raise ValueError("an edge scale must be positive")
        return self._edge(Edge(src, dst, residual, scale=scale, random_feedback=random_feedback))

    def conv(self, src: State, dst: State, *, shape: tuple, kernel, out_channels: int, stride=1,
             padding=0, pool: Optional[int] = None) -> Edge:
        """A convolution edge. `shape` is the (channels, height, width) of `src`; `dst` must have the output size.

        `kernel`, `stride` and `padding` are an int or a (height, width) pair.

        `pool` max-pools the output with a square window of that size, so `dst` is the pooled size.
        """
        c, h, w = shape
        if c * h * w != src.width:
            raise ValueError(f"shape {shape} holds {c * h * w} values but the source state is {src.width} wide")
        (k_h, k_w), (s_h, s_w), (p_h, p_w) = (_pair(v) for v in (kernel, stride, padding))
        out_h, out_w = (h + 2 * p_h - k_h) // s_h + 1, (w + 2 * p_w - k_w) // s_w + 1
        if out_h < 1 or out_w < 1:
            raise ValueError("this convolution produces no output")
        if pool:
            dst.pool = (pool, pool, pool, pool)
            out_h, out_w = (out_h - pool) // pool + 1, (out_w - pool) // pool + 1
        if out_channels * out_h * out_w != dst.width:
            raise ValueError(f"this convolution produces {out_channels * out_h * out_w} values but the destination "
                             f"state is {dst.width} wide")
        geometry = dict(in_c=c, in_h=h, in_w=w, out_c=out_channels, k_h=k_h, k_w=k_w, stride_h=s_h,
                        stride_w=s_w, pad_h=p_h, pad_w=p_w)
        return self._edge(Edge(src, dst, conv=geometry))

    def mu_pc(self) -> None:
        """muPC scaling (Innocenti et al., Table 1) for a chain of dense edges.

        Sets each edge's scale to d_in^-1/2 (first), 1/N (last) or (N L)^-1/2 (the rest), where L is the number of
        edges and N the widest hidden state, and makes the weights start at unit variance. Call it after every edge
        is connected.
        """
        if len(self.edges) != len(self.states) - 1 or any(e.conv or e.dst is not self.states[i + 1] or e.src is not self.states[i]
                                 for i, e in enumerate(self.edges)):
            raise ValueError("mu_pc needs a chain of dense edges, one from each state to the next")
        count = len(self.edges)
        hidden = [s.width for s in self.states[1:-1]]
        widest = max(hidden) if hidden else self.states[-1].width
        for l, e in enumerate(self.edges, start=1):
            e.scale = (self.states[0].width ** -0.5 if l == 1 else 1.0 / widest if l == count
                       else (widest * count) ** -0.5)
        self._unit_init = True

    def momentum(self, beta: float = 0.9) -> None:
        """Smooths the settling update of every hidden state: v = beta v + (1 - beta) g, then z += rate * v."""
        if not 0 <= beta < 1:
            raise ValueError("momentum beta must be in [0, 1)")
        if self.epc:
            raise ValueError("momentum does not work with ePC")
        self._momentum = beta

    def start_from_zero(self) -> None:
        """Hidden beliefs start each batch at zero instead of at the forward prediction."""
        self._zero_start = True

    def update_from_last_step(self) -> None:
        """The weights learn from the errors and activations of the last settling step, before its belief update.

        With no settling steps in between, this is the usual reading of "train on what the last step saw". Not
        available with iPC or ePC.
        """
        if self.ipc or self.epc or self._fresh_errors:
            raise ValueError("update_from_last_step needs the plain settle mode and not update_from_fresh_errors")
        self._stale_update = True

    def update_from_fresh_errors(self) -> None:
        """Recomputes every error from the final beliefs before the weights learn, instead of using the errors the
        last settling step left behind. Not with iPC, ePC or `update_from_last_step`."""
        if self.ipc or self.epc or self._stale_update:
            raise ValueError("update_from_fresh_errors needs the plain settle mode and not update_from_last_step")
        self._fresh_errors = True

    def track_energy(self) -> None:
        """Adds the ops that measure the energy of each training step, read with `Model.energy()`.

        The energy is 0.5 * sum(error^2) over every state but the input (a state with a precision adds
        0.5 * sum(p * raw^2) - 0.5 * batch * sum(log p)), measured on the final beliefs under the updated weights
        at the end of the step. That costs one extra forward pass per step. It is not available with ePC or a
        cross-entropy output.
        """
        if self.epc:
            raise ValueError("the energy readout does not work with ePC")
        self._energy = True

    def center_weights(self) -> None:
        """Subtracts each weight row's mean after every training step. Not available with iPC."""
        if self.ipc:
            raise ValueError("weight centering needs a training step to finish first, so it does not work with ipc")
        self._center = True

    def feedback(self, source: State, *, mode: str = "step", rate: float = 1e-2, target: str = "hebbian",
                 optimizer: str = "sgd", before_settle: bool = False, decay: float = 0.0,
                 step_decay: Optional[float] = None) -> None:
        """Sends the output error straight to every hidden state through a learned feedback matrix (direct feedback).

        Args:
            source: the output state whose error is sent.
            mode: `step` trains the weights with a separate step at `rate`. `sum` adds the feedback error to the
                local error and lets the optimizer take one step on the sum.
            rate: learning rate of the feedback matrices (and of the `step` mode feedback step).
            target: what each feedback matrix learns. `hebbian` follows the activity, `chain` is DFP (it follows
                W^T of the matrix above, so every hidden state needs one outgoing edge), `shared` makes every
                hidden state below the top one read the top hidden state's matrix (equal hidden widths).
            optimizer: `sgd`, `adam` or `adamw` for the feedback matrices.
            before_settle: run the feedback step before the settling loop instead of after it, and recompute the
                predictions from the changed weights (DKPPCN).
            decay: weight decay of the feedback matrices (none by default).
            step_decay: weight decay inside the `step` mode feedback step. None uses the weights' decay.
        """
        if source.role != "terminal":
            raise ValueError("feedback must come from the output state")
        if self._feedback is not None:
            raise ValueError("feedback is already set")
        for name, value, allowed in (("mode", mode, ("step", "sum")), ("target", target, ("hebbian", "chain", "shared")),
                                     ("optimizer", optimizer, ("sgd", "adam", "adamw"))):
            if value not in allowed:
                raise ValueError(f"unknown feedback {name} '{value}' (use {', '.join(allowed)})")
        self._feedback = dict(source=source, mode=mode, rate=rate, target=target, optimizer=optimizer,
                              before_settle=before_settle, decay=decay, step_decay=step_decay)

    def to_spec(self, optimizer: SGD = SGD()) -> dict:
        """The dict the engine compiles. Useful for saving, diffing and the tests; not for writing by hand."""
        self._validate()
        scalars = {"lr": optimizer.lr, "decay": optimizer.decay, "ir": self.inference_rate}
        states = []
        for s in self.states:
            d = {"name": s.name, "width": s.width, "role": s.role, "act": s.act}
            if s.role == "terminal":
                d["loss"] = s.loss
            if s.precision_rate is not None:
                scalars[f"pr_{s.name}"] = s.precision_rate
                d["precision"] = {"kind": "diagonal", "rate": f"pr_{s.name}", "order": s.precision_order}
            if s.belief_act:
                d["belief_act"] = True
            if s.pool:
                d["pool"] = dict(k_h=s.pool[0], k_w=s.pool[1], stride_h=s.pool[2], stride_w=s.pool[3])
            states.append(d)
        params, edges, rules = {}, [], []
        fb = self._feedback
        if fb:
            scalars["fl"] = fb["rate"]
            if fb["decay"]:
                scalars["psi_decay"] = fb["decay"]
            if fb["step_decay"] is not None:
                scalars["step_decay"] = fb["step_decay"]
        for i, e in enumerate(self.edges):
            if e.conv:
                c = e.conv
                params[f"W{i}"], params[f"b{i}"] = [c["out_c"], c["in_c"], c["k_h"], c["k_w"]], [c["out_c"]]
            else:
                params[f"W{i}"], params[f"b{i}"] = [e.dst.width, e.src.width], [e.dst.width]
            edge = {"kind": "predict", "src": e.src.name, "dst": e.dst.name, "W": f"W{i}", "b": f"b{i}",
                    "residual": e.residual}
            if e.scale != 1.0:
                edge["scale"] = e.scale
            if e.random_feedback:
                edge["back"] = f"E{i}"
                params[f"E{i}"] = list(params[f"W{i}"])
            if e.conv:
                edge["conv"] = e.conv
            edges.append(edge)
            error = [{"kind": "local"}]
            if fb and e.dst.role == "hidden":
                term = {"kind": "feedback", "via": f"Psi{self._index(e.dst)}", "source": fb["source"].name,
                        "apply": "sgd" if fb["mode"] == "step" else "sum"}
                if fb["mode"] == "step":
                    term.update(lr="fl", decay="decay" if fb["step_decay"] is None else "step_decay")
                error.append(term)
            rules.append({"kind": "weights", "edge": i, "error": error,
                          "opt": {"kind": optimizer.kind, "lr": "lr", "decay": "decay"}})
        if fb:
            rules += self._psi_rules(params, fb)
        settle = {"ipc": self.ipc, "epc": self.epc}
        periodic = []
        if self._momentum is not None:
            scalars["beta"] = self._momentum
            settle["momentum"] = "beta"
        if self._center:
            periodic.append({"every": 1, "kind": "center_rows", "rate": "", "params": [f"W{i}" for i in range(len(edges))]})
        spec = {"scalars": scalars, "states": states, "edges": edges, "params": params, "rules": rules,
                "periodic": periodic, "settle": settle}
        if self._energy:
            spec["energy"] = True
        if self._zero_start or self._stale_update or self._fresh_errors or (fb and fb["before_settle"]):
            spec["compat"] = {"zero_start": self._zero_start, "stale_update": self._stale_update,
                              "fresh_errors": self._fresh_errors}
            if fb and fb["before_settle"]:
                spec["compat"]["feedback_before_settle"] = True
        return spec

    def compile(self, batch_size: int, *, optimizer: SGD = SGD(), device: str = "cpu", seed: int = 0) -> "Model":
        """Compiles the graph for a fixed batch size and initialises the weights (scaled normal, biases zero)."""
        spec = self.to_spec(optimizer)
        model = Model(dy.GraphModel(spec, batch_size, device), spec, self._unit_init)
        model.initialize(seed)
        return model

    def _index(self, s: State) -> int:
        return next(i for i, t in enumerate(self.states) if t is s)

    def _psi_rules(self, params: dict, fb: dict) -> list:
        hidden = [s for s in self.states if s.role == "hidden"]
        top = hidden[-1]
        rules = []
        for s in hidden:
            k = self._index(s)
            params[f"Psi{k}"] = [s.width, fb["source"].width]
            target = {"kind": "hebbian", "source": fb["source"].name}
            if fb["target"] == "chain":
                out = [i for i, e in enumerate(self.edges) if e.src is s]
                target = {"kind": "chain", "of": f"W{out[0]}", "rate": "fl",
                          "above": None if self.edges[out[0]].dst.role == "terminal" else f"Psi{self._index(self.edges[out[0]].dst)}"}
            elif fb["target"] == "shared" and s is not top:
                target = {"kind": "alias", "of": f"Psi{self._index(top)}"}
            rule = {"kind": "psi", "param": f"Psi{k}", "state": s.name, "target": target,
                    "opt": {"kind": fb["optimizer"], "lr": "fl"}}
            if fb["decay"]:
                rule["opt"]["decay"] = "psi_decay"
            out_scale = next((e.scale for e in self.edges if e.src is s), 1.0)
            if out_scale != 1.0 and target["kind"] == "hebbian":
                rule["scale"] = out_scale
            rules.append(rule)
        return rules

    def _add(self, s: State) -> State:
        if any(t.name == s.name for t in self.states):
            raise ValueError(f"duplicate state name {s.name}")
        self.states.append(s)
        return s

    def _edge(self, e: Edge) -> Edge:
        for s in (e.src, e.dst):
            if not any(s is t for t in self.states):
                raise ValueError("both states of an edge must belong to this graph")
        if e.dst.role == "input":
            raise ValueError("nothing can predict the input")
        self.edges.append(e)
        return e

    def _need_input(self) -> None:
        if not self.states:
            raise ValueError("make the input first: g.input(width)")

    def _validate(self) -> None:
        if not any(s.role == "terminal" for s in self.states):
            raise ValueError("the graph has no output: call g.output(width)")
        if self.states[-1].role != "terminal":
            raise ValueError("the output must be the last state made")
        for s in self.states[1:]:
            if not any(e.dst is s for e in self.edges):
                raise ValueError(f"nothing predicts state {s.name}: connect it from an earlier state")
        fb = self._feedback
        if not fb:
            return
        hidden = [s for s in self.states if s.role == "hidden"]
        if any(e.conv for e in self.edges):
            raise ValueError("feedback does not work with convolution edges")
        if fb["target"] == "chain" and any(sum(e.src is s for e in self.edges) != 1 for s in hidden):
            raise ValueError("chain feedback needs every hidden state to have exactly one outgoing edge")
        if fb["target"] == "shared" and len({s.width for s in hidden}) > 1:
            raise ValueError("shared feedback needs every hidden state to have the same width")


@dataclass
class Model:
    """A compiled graph. `raw` is the underlying GraphModel."""

    raw: "dy.GraphModel"
    spec: dict = field(repr=False)
    unit_init: bool = False

    def initialize(self, seed: int = 0) -> None:
        """Weights ~ N(0, 1/fan_in) (N(0, 1) under muPC), biases zero, seeded."""
        rng = np.random.default_rng(seed)
        if not self.spec:
            raise ValueError("a loaded model already holds its weights")
        for name, shape in self.spec["params"].items():
            if name[0] == "E":
                self.raw.set_param(name, rng.uniform(-0.3, 0.3, shape).astype(np.float32))
            elif name[0] in "WP":
                fan_in = int(np.prod(shape[1:]))
                std = 1.0 if self.unit_init and name[0] == "W" else 1.0 / np.sqrt(fan_in)
                self.raw.set_param(name, (rng.standard_normal(shape) * std).astype(np.float32))
            else:
                self.raw.set_param(name, np.zeros(shape, np.float32))

    def train_step(self, x: np.ndarray, y: np.ndarray, inference_steps: int = 20) -> None:
        """One step on a batch: x is [batch, in], y is [batch, out], float32."""
        self.raw.train_step(np.ascontiguousarray(x, np.float32), np.ascontiguousarray(y, np.float32), inference_steps)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The prediction for a batch, [batch, out]."""
        return self.raw.predict(np.ascontiguousarray(x, np.float32), self.raw.output_width)

    def energy(self) -> float:
        """The energy of the last training step (see `Graph.track_energy`). Needs `Graph.track_energy()`; reading it waits for the step."""
        return self.raw.energy()

    def set_learning_rate(self, lr: float) -> None:
        self.raw.set_scalar("lr", lr)

    def save(self, path: str, trainable: bool = True) -> None:
        self.raw.save(path, trainable)

    @classmethod
    def load(cls, path: str, batch_size: int, device: str = "cpu") -> "Model":
        raw = dy.GraphModel.load(path, batch_size, device)
        return cls(raw, {})
