"""Builders for the Phase 0 cases. Each returns a spec dict (see spec.py).

The point of this file is that every learning rule in the design doc's table is a few lines here and
needs no new interpreter code: the default FullPCN, cross-entropy, residual, Kolen-Pollack Psi,
feedback through the optimizer, iPC, ePC, the DFP chain, shared feedback, an orthogonality job, and a
streaming model with a temporal edge.
"""
from __future__ import annotations

import copy
from typing import Any


def fullpcn_spec(
    sizes: list[int],
    acts: list[str],
    *,
    loss: str = "mse",
    residual: bool = False,
    feedback: str = "sgd",
    opt: str = "sgd",
    psi_opt: str = "sgd",
    ipc: bool = False,
    epc: bool = False,
    lr: float = 1e-2,
    ir: float = 0.1,
    fl: float = 1e-2,
    decay: float = 1e-3,
) -> dict[str, Any]:
    """The spec of a layered FullPCN. sizes = [input, hidden..., output], acts has one entry per layer.

    feedback: "sgd"  direct-feedback step at the feedback rate on its own (today's default)
              "sum"  the feedback error joins the local error and goes through the optimizer
              "off"  no direct feedback
    """
    n = len(sizes) - 1
    names = ["x"] + [f"h{i}" for i in range(1, n)] + ["y"]
    states = [{"name": names[0], "width": sizes[0], "role": "input", "act": "linear"}]
    for i in range(1, n + 1):
        role = "terminal" if i == n else "hidden"
        s = {"name": names[i], "width": sizes[i], "role": role, "act": acts[i - 1]}
        if role == "terminal":
            s["loss"] = loss
        states.append(s)
    params: dict[str, list[int]] = {}
    edges, rules = [], []
    for i in range(n):
        params[f"W{i}"], params[f"b{i}"] = [sizes[i + 1], sizes[i]], [sizes[i + 1]]
        edges.append({"kind": "predict", "src": names[i], "dst": names[i + 1], "W": f"W{i}", "b": f"b{i}",
                      "residual": bool(residual and 1 <= i <= n - 2)})
        error: list[dict[str, Any]] = [{"kind": "local"}]
        if feedback != "off" and i < n - 1:
            term: dict[str, Any] = {"kind": "feedback", "via": f"Psi{i + 1}", "source": "y", "apply": feedback}
            if feedback == "sgd":
                term.update(lr="fl", decay="decay")
            error.append(term)
        rules.append({"kind": "weights", "edge": i, "error": error, "opt": {"kind": opt, "lr": "lr", "decay": "decay"}})
    for i in range(n):
        params[f"Psi{i}"] = [sizes[i], sizes[-1]]
        rules.append({"kind": "psi", "param": f"Psi{i}", "state": names[i], "target": {"kind": "hebbian", "source": "y"},
                      "opt": {"kind": psi_opt, "lr": "fl", **({} if psi_opt == "sgd" else {"decay": "decay"})}})
    return {"scalars": {"lr": lr, "ir": ir, "fl": fl, "decay": decay}, "states": states, "edges": edges,
            "params": params, "rules": rules, "periodic": [], "settle": {"ipc": ipc, "epc": epc},
            "compat": {"stale_input_pre": True}}


def with_chain(spec: dict[str, Any], rate: str = "fl") -> dict[str, Any]:
    """DFP: every Psi moves toward W^T Psi_above instead of following activity."""
    out = copy.deepcopy(spec)
    n = len(out["edges"])
    for r in out["rules"]:
        if r["kind"] == "psi":
            i = int(r["param"][3:])
            r["target"] = {"kind": "chain", "of": f"W{i}", "above": None if i == n - 1 else f"Psi{i + 1}", "rate": rate}
    return out


def with_shared_feedback(spec: dict[str, Any]) -> dict[str, Any]:
    """Shared feedback: every hidden state below the top one reads the top hidden state's Psi."""
    out = copy.deepcopy(spec)
    n = len(out["edges"])
    top = f"Psi{n - 1}"
    for r in out["rules"]:
        if r["kind"] == "psi" and 1 <= int(r["param"][3:]) < n - 1:
            r["target"] = {"kind": "alias", "of": top}
    return out


def with_orthogonality(spec: dict[str, Any], every: int, rate: float) -> dict[str, Any]:
    """A periodic step toward orthonormal W on every edge except the one into the terminal state."""
    out = copy.deepcopy(spec)
    out["scalars"]["orth"] = rate
    out["periodic"].append({"every": every, "kind": "orthogonality", "rate": "orth",
                            "params": [e["W"] for e in out["edges"][:-1]]})
    return out


def streaming_spec(d_in: int, d_hid: int, d_out: int, lr: float = 1e-2, ir: float = 0.1) -> dict[str, Any]:
    """x -> h -> y, plus a temporal edge h(t-1) -> h(t): a recurrent state carried between samples."""
    states = [
        {"name": "x", "width": d_in, "role": "input", "act": "linear"},
        {"name": "h", "width": d_hid, "role": "hidden", "act": "tanh"},
        {"name": "y", "width": d_out, "role": "terminal", "act": "linear", "loss": "mse"},
    ]
    edges = [
        {"kind": "predict", "src": "x", "dst": "h", "W": "Wx", "b": "bh"},
        {"kind": "temporal", "src": "h", "dst": "h", "W": "U", "b": None},
        {"kind": "predict", "src": "h", "dst": "y", "W": "Wo", "b": "bo"},
    ]
    params = {"Wx": [d_hid, d_in], "bh": [d_hid], "U": [d_hid, d_hid], "Wo": [d_out, d_hid], "bo": [d_out]}
    rules = [{"kind": "weights", "edge": i, "error": [{"kind": "local"}], "opt": {"kind": "sgd", "lr": "lr"}} for i in range(3)]
    return {"scalars": {"lr": lr, "ir": ir}, "states": states, "edges": edges, "params": params, "rules": rules,
            "periodic": [], "settle": {"ipc": False, "epc": False}}


def graph_spec(
    states: list[tuple[str, int, str]],
    edges: list[tuple],
    *,
    loss: str = "mse",
    feedback: bool = False,
    opt: str = "sgd",
    ipc: bool = False,
    lr: float = 1e-2,
    ir: float = 0.1,
    fl: float = 1e-2,
    decay: float = 1e-3,
) -> dict[str, Any]:
    """Any acyclic graph of predict edges. states = [(name, width, act)], first the input, last the terminal.
    edges = [(src, dst)] or [(src, dst, "residual")]. With feedback, every hidden state gets a Psi."""
    width = {name: w for name, w, _ in states}
    spec_states = [{"name": name, "width": w, "role": "input" if i == 0 else "terminal" if i == len(states) - 1 else "hidden",
                    "act": act} for i, (name, w, act) in enumerate(states)]
    spec_states[-1]["loss"] = loss
    term = states[-1][0]
    spec_edges, params, rules = [], {}, []
    for i, edge in enumerate(edges):
        src, dst = edge[0], edge[1]
        spec_edges.append({"kind": "predict", "src": src, "dst": dst, "W": f"W{i}", "b": f"b{i}", "residual": "residual" in edge[2:]})
        params[f"W{i}"], params[f"b{i}"] = [width[dst], width[src]], [width[dst]]
        error: list[dict[str, Any]] = [{"kind": "local"}]
        if feedback and dst != term:
            error.append({"kind": "feedback", "via": f"Psi_{dst}", "source": term, "apply": "sgd", "lr": "fl", "decay": "decay"})
        rules.append({"kind": "weights", "edge": i, "error": error, "opt": {"kind": opt, "lr": "lr", "decay": "decay"}})
    if feedback:
        for name, w, _ in states[1:-1]:
            params[f"Psi_{name}"] = [w, width[term]]
            rules.append({"kind": "psi", "param": f"Psi_{name}", "state": name, "target": {"kind": "hebbian", "source": term},
                          "opt": {"kind": "sgd", "lr": "fl"}})
    return {"scalars": {"lr": lr, "ir": ir, "fl": fl, "decay": decay}, "states": spec_states, "edges": spec_edges,
            "params": params, "rules": rules, "periodic": [], "settle": {"ipc": ipc, "epc": False},
            "compat": {"stale_input_pre": True}}


def with_precision(spec: dict[str, Any], rate: float = 1e-2, order: str = "after_weights",
                   terminal: bool = True) -> dict[str, Any]:
    """Gives every hidden state a learned per-unit precision, and the terminal one too unless it is
    cross-entropy or `terminal` is off."""
    spec = copy.deepcopy(spec)
    spec["scalars"]["pr"] = rate
    for st in spec["states"]:
        if st["role"] == "hidden" or (terminal and st["role"] == "terminal" and st.get("loss") != "ce"):
            st["precision"] = {"kind": "diagonal", "rate": "pr", "order": order}
    return spec


def discriminative_spec(sizes: list[int], acts: list[str], *, order: str, rate: float = 5e-2, opt: str = "sgd",
                        lr: float = 1e-2, ir: float = 0.1, decay: float = 1e-3, zero_start: bool = False) -> dict[str, Any]:
    """The precision-weighted network of the C++ library: hidden states carry a precision, the terminal does not,
    and the weights learn from the last settling step as it was. `before_weights` with a projected start is
    train_step_with_projection, `after_weights` with a zero start is train_step."""
    spec = with_precision(fullpcn_spec(sizes, acts, opt=opt, feedback="off", lr=lr, ir=ir, decay=decay),
                          rate=rate, order=order, terminal=False)
    spec["compat"] = {"stale_input_pre": True, "stale_update": True, "zero_start": zero_start}
    return spec


def conv_spec(input_shape: tuple[int, int, int], layers: list[tuple[int, int, int, int, str]], *, head: tuple[int, str] | None = None,
              loss: str = "mse", residual: bool = False, opt: str = "sgd", lr: float = 1e-2, ir: float = 0.1,
              decay: float = 1e-3, zero_start: bool = False, stale_update: bool = True) -> dict[str, Any]:
    """A chain of convolution edges. layers = [(out channels, kernel, stride, pad, activation[, pool window])]. Without a head
    the last state is the terminal and holds the last convolution's output, as the library's convolutional
    networks do. A head = (width, activation) adds a dense edge from the last convolution to the terminal."""
    channels, height, width = input_shape
    states = [{"name": "x", "width": channels * height * width, "role": "input", "act": "linear"}]
    edges, params, rules = [], {}, []

    def add_rule(i: int) -> None:
        rules.append({"kind": "weights", "edge": i, "error": [{"kind": "local"}], "opt": {"kind": opt, "lr": "lr", "decay": "decay"}})

    for i, (out_c, k, stride, pad, act, *pooling) in enumerate(layers):
        out_h, out_w = (height + 2 * pad - k) // stride + 1, (width + 2 * pad - k) // stride + 1
        last = i == len(layers) - 1 and head is None
        state = {"name": "y" if last else f"h{i + 1}", "width": out_c * out_h * out_w, "role": "terminal" if last else "hidden", "act": act}
        if pooling:
            window, step = pooling[0], pooling[0]
            state["pool"] = {"k_h": window, "k_w": window, "stride_h": step, "stride_w": step}
            out_h, out_w = (out_h - window) // step + 1, (out_w - window) // step + 1
            state["width"] = out_c * out_h * out_w
        if last:
            state["loss"] = loss
        states.append(state)
        conv = {"in_c": channels, "in_h": height, "in_w": width, "out_c": out_c, "k_h": k, "k_w": k,
                "stride_h": stride, "stride_w": stride, "pad_h": pad, "pad_w": pad}
        same = states[i]["width"] == state["width"]
        edges.append({"kind": "predict", "src": states[i]["name"], "dst": state["name"], "W": f"W{i}", "b": f"b{i}",
                      "residual": bool(residual and same and 1 <= i), "conv": conv})
        params[f"W{i}"], params[f"b{i}"] = [out_c, channels, k, k], [out_c]
        add_rule(i)
        channels, height, width = out_c, out_h, out_w
    if head is not None:
        i = len(layers)
        states.append({"name": "y", "width": head[0], "role": "terminal", "act": head[1], "loss": loss})
        edges.append({"kind": "predict", "src": states[i]["name"], "dst": "y", "W": f"W{i}", "b": f"b{i}", "residual": False})
        params[f"W{i}"], params[f"b{i}"] = [head[0], states[i]["width"]], [head[0]]
        add_rule(i)
    return {"scalars": {"lr": lr, "ir": ir, "fl": 0.0, "decay": decay}, "states": states, "edges": edges, "params": params,
            "rules": rules, "periodic": [], "settle": {"ipc": False, "epc": False},
            "compat": {"stale_input_pre": True, "stale_update": stale_update, "zero_start": zero_start}}
