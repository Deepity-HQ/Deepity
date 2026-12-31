"""The Phase 0 spec: a plain dict, so it is JSON-native and can be stored in a model file later.

Layout (see docs/design/graph-runtime.md, sections 3 and 4):

    scalars   {name: float}                     runtime numbers (rates, decay)
    states    [{name, width, role, act, loss, precision}]  role: input | hidden | terminal; act is the
                                                activation applied to this state's own prediction; precision is
                                                {kind, rate, order} and scales this state's error by a learned
                                                per-unit weight
    edges     [{kind, src, dst, W, b, residual}]  kind: predict | temporal
    params    {name: shape}
    rules     [weight rules, psi rules]
    periodic  [{every, kind, params, rate}]
    settle    {ipc, epc}
"""
from __future__ import annotations

import json
from typing import Any

ACTS = ("linear", "tanh", "relu", "sigmoid")
OPTS = ("sgd", "adam", "adamw")
TARGETS = ("hebbian", "chain", "fixed", "alias")
PRECISIONS = ("diagonal",)


def to_json(spec: dict[str, Any]) -> str:
    return json.dumps(spec, indent=1, sort_keys=True)


def from_json(text: str) -> dict[str, Any]:
    return json.loads(text)


def state_index(spec: dict[str, Any]) -> dict[str, int]:
    return {s["name"]: i for i, s in enumerate(spec["states"])}


def topo_order(spec: dict[str, Any]) -> list[str]:
    """States in an order where every predict edge goes forward. Temporal edges are ignored here."""
    names = [s["name"] for s in spec["states"]]
    preds: dict[str, set[str]] = {n: set() for n in names}
    for e in spec["edges"]:
        if e["kind"] == "predict":
            preds[e["dst"]].add(e["src"])
    order: list[str] = []
    done: set[str] = set()
    while len(order) < len(names):
        ready = [n for n in names if n not in done and preds[n] <= done]
        if not ready:
            raise ValueError("the predict edges contain a cycle (only temporal edges may go backward)")
        order.append(ready[0])
        done.add(ready[0])
    return order


def terminal_name(spec: dict[str, Any]) -> str:
    return next(s["name"] for s in spec["states"] if s["role"] == "terminal")


def validate(spec: dict[str, Any]) -> None:
    """Compile-time checks. Raises ValueError with a message that names the problem."""
    states = {s["name"]: s for s in spec["states"]}
    if len(states) != len(spec["states"]):
        raise ValueError("state names must be unique")
    roles = [s["role"] for s in spec["states"]]
    if roles.count("input") != 1 or roles.count("terminal") != 1:
        raise ValueError("a spec needs exactly one input state and one terminal state")
    for s in spec["states"]:
        if s["act"] not in ACTS:
            raise ValueError(f"state {s['name']}: unknown activation {s['act']!r}")
        if s.get("loss", "mse") not in ("mse", "ce"):
            raise ValueError(f"state {s['name']}: unknown loss {s['loss']!r}")
        if "precision" in s:
            _check_precision(spec, s)
    params = spec["params"]
    for e in spec["edges"]:
        if e["kind"] not in ("predict", "temporal"):
            raise ValueError(f"unknown edge kind {e['kind']!r}")
        if e["src"] not in states or e["dst"] not in states:
            raise ValueError(f"edge {e['src']} -> {e['dst']}: unknown state")
        want = [states[e["dst"]]["width"], states[e["src"]]["width"]]
        if e.get("conv"):
            c = e["conv"]
            out_h = (c["in_h"] + 2 * c["pad_h"] - c["k_h"]) // c["stride_h"] + 1
            out_w = (c["in_w"] + 2 * c["pad_w"] - c["k_w"]) // c["stride_w"] + 1
            if e["kind"] != "predict":
                raise ValueError("a convolution edge must be a predict edge")
            dst_width = c["out_c"] * out_h * out_w
            if "pool" in states[e["dst"]]:
                p = states[e["dst"]]["pool"]
                dst_width = c["out_c"] * ((out_h - p["k_h"]) // p.get("stride_h", p["k_h"]) + 1) * ((out_w - p["k_w"]) // p.get("stride_w", p["k_w"]) + 1)
            if states[e["src"]]["width"] != c["in_c"] * c["in_h"] * c["in_w"] or states[e["dst"]]["width"] != dst_width:
                raise ValueError(f"edge {e['src']} -> {e['dst']}: the state widths do not match the convolution")
            want = [c["out_c"], c["in_c"], c["k_h"], c["k_w"]]
        if list(params[e["W"]]) != want:
            raise ValueError(f"param {e['W']} has shape {params[e['W']]}, the edge needs {want}")
        if e.get("residual") and states[e["src"]]["width"] != states[e["dst"]]["width"]:
            raise ValueError(f"edge {e['src']} -> {e['dst']}: a residual edge needs equal widths")
        if e["kind"] == "temporal" and e.get("residual"):
            raise ValueError("a temporal edge cannot be residual")
    topo_order(spec)

    term = terminal_name(spec)
    edge_ids = set(range(len(spec["edges"])))
    for r in spec["rules"]:
        if r["kind"] == "weights":
            if r["edge"] not in edge_ids:
                raise ValueError(f"weight rule names edge {r['edge']}, which does not exist")
            if r["opt"]["kind"] not in OPTS:
                raise ValueError(f"unknown optimizer {r['opt']['kind']!r}")
            for term_ in r["error"]:
                if term_["kind"] not in ("local", "feedback"):
                    raise ValueError(f"unknown error source {term_['kind']!r}")
                if term_["kind"] == "feedback":
                    _check_feedback(spec, r, term_, term)
        elif r["kind"] == "psi":
            _check_psi(spec, r)
        else:
            raise ValueError(f"unknown rule kind {r['kind']!r}")
    if spec["settle"].get("ipc") and any(
        t["kind"] == "feedback" and t.get("apply") == "sum" for r in spec["rules"] if r["kind"] == "weights" for t in r["error"]
    ):
        raise ValueError("a summed feedback error cannot be combined with iPC: the pending error would never be consumed")
    if spec["settle"].get("ipc") and spec["settle"].get("epc"):
        raise ValueError("iPC and ePC cannot be combined")
    for p in spec.get("periodic", []):
        if p["kind"] != "orthogonality":
            raise ValueError(f"unknown periodic job {p['kind']!r}")
        if p["every"] < 1:
            raise ValueError("a periodic job needs every >= 1")


def _check_precision(spec, state) -> None:
    p, name = state["precision"], state["name"]
    if p["kind"] not in PRECISIONS:
        raise ValueError(f"state {name}: unknown precision kind {p['kind']!r}")
    if p.get("order", "after_weights") not in ("before_weights", "after_weights"):
        raise ValueError(f"state {name}: a precision order is before_weights or after_weights")
    if p["rate"] not in spec["scalars"]:
        raise ValueError(f"state {name}: the precision rate {p['rate']!r} is not a scalar")
    if state["role"] == "input":
        raise ValueError(f"state {name}: the input has no error to weight")
    if state.get("loss") == "ce":
        raise ValueError(f"state {name}: a cross-entropy error is not weighted")
    if spec["settle"].get("ipc") or spec["settle"].get("epc"):
        raise ValueError(f"state {name}: precision needs the plain settle mode")


def _check_feedback(spec, rule, term_, term) -> None:
    states = {s["name"]: s for s in spec["states"]}
    edge = spec["edges"][rule["edge"]]
    if term_["source"] != term:
        raise ValueError("a feedback term must name the terminal state as its source")
    if edge["dst"] == term:
        raise ValueError("the edge into the terminal state has no feedback term (it trains from the true error)")
    if term_.get("apply") not in ("sgd", "sum"):
        raise ValueError("a feedback term needs apply = 'sgd' (own step at a rate) or 'sum' (joins the local error)")
    shape = spec["params"].get(term_["via"])
    want = [states[edge["dst"]]["width"], states[term]["width"]]
    if shape is None or list(shape) != want:
        raise ValueError(f"feedback via {term_['via']} needs a param of shape {want}, got {shape}")


def _check_psi(spec, rule) -> None:
    kind = rule["target"]["kind"]
    if kind not in TARGETS:
        raise ValueError(f"unknown psi target {kind!r}")
    if rule["param"] not in spec["params"]:
        raise ValueError(f"psi rule names param {rule['param']}, which does not exist")
    if kind == "alias":
        other = rule["target"]["of"]
        if list(spec["params"][other]) != list(spec["params"][rule["param"]]):
            raise ValueError(f"alias {rule['param']} -> {other}: shapes differ")
    if kind == "chain":
        w = rule["target"]["of"]
        if w not in spec["params"]:
            raise ValueError(f"chain target names param {w}, which does not exist")
