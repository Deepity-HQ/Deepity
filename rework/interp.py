"""A slow NumPy interpreter for a Phase 0 spec. It exists to check that the spec vocabulary can say what
the fixed C++ classes do, and to be the reference the real compiler is tested against later.

It follows FullPCNetworkT's phase order step for step (see docs/design/graph-runtime.md, section 3.4):
clamp, project, settle, feedback, update, housekeeping. Arithmetic is float32.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .spec import terminal_name, topo_order, validate

F = np.float32
ADAM_B1, ADAM_B2, ADAM_EPS = F(0.9), F(0.999), F(1e-8)


def act(name: str, x: np.ndarray) -> np.ndarray:
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, F(0))
    if name == "sigmoid":
        return (F(1) / (F(1) + np.exp(-x))).astype(F)
    return x


def dact(name: str, pre: np.ndarray) -> np.ndarray:
    """Derivative of the activation, taken at the pre-activation."""
    if name == "tanh":
        return (F(1) - np.tanh(pre) ** 2).astype(F)
    if name == "relu":
        return (pre > 0).astype(F)
    if name == "sigmoid":
        s = F(1) / (F(1) + np.exp(-pre))
        return (s * (F(1) - s)).astype(F)
    return np.ones_like(pre)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).astype(F)


class Interpreter:
    def __init__(self, spec: dict[str, Any], params: dict[str, np.ndarray]) -> None:
        validate(spec)
        self.spec = spec
        self.sc = {k: F(v) for k, v in spec["scalars"].items()}
        self.states = {s["name"]: s for s in spec["states"]}
        self.order = topo_order(spec)
        self.term = terminal_name(spec)
        self.inp = next(s["name"] for s in spec["states"] if s["role"] == "input")
        self.p: dict[str, np.ndarray] = {k: np.array(v, dtype=F) for k, v in params.items()}
        for r in spec["rules"]:  # an alias is the same array, so only the owner trains it
            if r["kind"] == "psi" and r["target"]["kind"] == "alias":
                self.p[r["param"]] = self.p[r["target"]["of"]]
        self.adam: dict[tuple, dict[str, Any]] = {}
        self.steps: dict[tuple, int] = {}
        self.prev: dict[str, np.ndarray] = {}
        self.samples = 0
        self.last: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] = ({}, {})
        # The C++ input layer is clamped, so it caches its prediction and pre-activation at project time. A direct
        # feedback step later in the same batch changes W, but the local update still sees the cached derivative.
        self.stale_input_pre = bool(spec.get("compat", {}).get("stale_input_pre"))
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.ipc = bool(spec["settle"].get("ipc"))
        self.epc = bool(spec["settle"].get("epc"))
        self.weight_rules = {r["edge"]: (i, r) for i, r in enumerate(spec["rules"]) if r["kind"] == "weights"}
        self.psi_rules = [(i, r) for i, r in enumerate(spec["rules"]) if r["kind"] == "psi"]
        if self.epc and any(e["kind"] == "temporal" for e in spec["edges"]):
            raise ValueError("ePC with temporal edges is not specified")


    def _in_edges(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.spec["edges"] if e["dst"] == name]

    def _out_edges(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.spec["edges"] if e["src"] == name and e["kind"] == "predict"]

    def _source(self, e: dict[str, Any], z: dict[str, np.ndarray]) -> np.ndarray:
        if e["kind"] == "temporal":
            return self.prev.get(e["src"], np.zeros_like(z[e["src"]]))
        return z[e["src"]]

    def _mu(self, name: str, z: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The prediction of one state from the current beliefs, and its pre-activation."""
        edges = self._in_edges(name)
        cached = self.stale_input_pre and all(e["src"] == self.inp and e["kind"] == "predict" for e in edges)
        if cached and name in self.cache:
            return self.cache[name]
        pre = sum((self._source(e, z) @ self.p[e["W"]].T for e in edges), np.zeros_like(z[name]))
        for e in edges:
            if e.get("b"):
                pre = pre + self.p[e["b"]]
        mu = act(self.states[name]["act"], pre)
        for e in edges:
            if e.get("residual"):
                mu = mu + z[e["src"]]
        if cached:
            self.cache[name] = (mu.astype(F), pre.astype(F))
        return mu.astype(F), pre.astype(F)

    def _forward(self, z: dict[str, np.ndarray]) -> tuple[dict, dict]:
        mu: dict[str, np.ndarray] = {}
        pre: dict[str, np.ndarray] = {}
        for n in self.order:
            if n != self.inp:
                mu[n], pre[n] = self._mu(n, z)
        return mu, pre

    def _error(self, name: str, z: np.ndarray, mu: np.ndarray) -> np.ndarray:
        if self.states[name].get("loss") == "ce":
            return (z - softmax(mu)).astype(F)
        return (z - mu).astype(F)


    def predict(self, x: np.ndarray, advance: bool = False) -> np.ndarray:
        """Forward pass. With advance=True the carried states move on, so a stream can be run sample by sample."""
        z = {n: np.zeros((x.shape[0], s["width"]), F) for n, s in self.states.items()}
        z[self.inp] = np.array(x, dtype=F)
        self.cache = {}
        self._project(z, clamped={self.inp})
        if advance:
            self._carry(z)
        return z[self.term].copy()

    def train_step(self, x: np.ndarray, y: np.ndarray, steps: int = 1) -> None:
        x, y = np.atleast_2d(np.array(x, dtype=F)), np.atleast_2d(np.array(y, dtype=F))
        B = x.shape[0]
        z = {n: np.zeros((B, s["width"]), F) for n, s in self.states.items()}
        e = {n: np.zeros((B, s["width"]), F) for n, s in self.states.items()}
        z[self.inp], z[self.term] = x, y
        self.cache = {}
        self._project(z, clamped={self.inp, self.term})
        mu, _ = self._forward(z)
        e[self.term] = self._error(self.term, z[self.term], mu[self.term])

        for _ in range(steps):
            if self.epc:
                self._epc_step(z, e)
            else:
                self._step(z, e)
            if self.ipc:
                self._update_weights(z, e)
                self.cache = {}

        self.last = (z, e)
        pending = self._feedback_phase(z, e)
        if not self.ipc:  # under iPC the weights already updated inside every settling step
            self._update_weights(z, e, pending)
        self._housekeeping(z)

    def _project(self, z: dict[str, np.ndarray], clamped: set[str]) -> None:
        for n in self.order:
            if n == self.inp:
                continue
            mu, _ = self._mu(n, z)
            if n not in clamped:
                z[n] = mu

    def _step(self, z: dict[str, np.ndarray], e: dict[str, np.ndarray]) -> None:
        mu, pre = self._forward(z)
        for n in self.order:
            e[n] = np.zeros_like(z[n]) if n == self.inp else self._error(n, z[n], mu[n])
        ir = self.sc["ir"]
        for n in self.order:
            if self.states[n]["role"] != "hidden":
                continue
            fb = np.zeros_like(z[n])
            skip = np.zeros_like(z[n])
            for ed in self._out_edges(n):
                j = ed["dst"]
                fb += (e[j] * dact(self.states[j]["act"], pre[j])) @ self.p[ed["W"]]
                if ed.get("residual"):
                    skip += e[j]
            z[n] = (z[n] + ir * (fb - e[n])).astype(F)
            z[n] = (z[n] + ir * skip).astype(F)

    def _epc_step(self, z: dict[str, np.ndarray], e: dict[str, np.ndarray]) -> None:
        """ePC: a forward sweep that rebuilds each belief as z_i = mu_{i-1} + e_i, then a backward sweep
        that moves each hidden error along the chained gradient. The graph must be a plain chain."""
        chain = self.order
        mu = {chain[1]: self._mu(chain[1], z)}
        for k in range(1, len(chain) - 1):
            z[chain[k]] = (mu[chain[k]][0] + e[chain[k]]).astype(F)
            mu[chain[k + 1]] = self._mu(chain[k + 1], z)
        e[self.term] = self._error(self.term, z[self.term], mu[self.term][0])

        ir = self.sc["ir"]
        adj_above, first = e[self.term], True
        for k in range(len(chain) - 2, 0, -1):
            ed = self._out_edges(chain[k])[0]
            scale = F(-1) if first else F(1)
            g = adj_above * dact(self.states[ed["dst"]]["act"], mu[ed["dst"]][1])
            adj = (scale * (g @ self.p[ed["W"]])).astype(F)
            if ed.get("residual"):
                adj = (adj + scale * adj_above).astype(F)
            e[chain[k]] = ((F(1) - ir) * e[chain[k]] - ir * adj).astype(F)
            adj_above, first = adj, False

    def _feedback_phase(self, z: dict[str, np.ndarray], e: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
        """Chain updates for Psi, then the direct-feedback error of every weight rule that asks for one."""
        pending: dict[int, np.ndarray] = {}
        for _, r in self.psi_rules:
            if r["target"]["kind"] == "chain":
                self._chain_update(r, exact=False)
        _, pre = self._forward(z)
        B = z[self.inp].shape[0]
        for ei, (_, rule) in self.weight_rules.items():
            edge = self.spec["edges"][ei]
            for term in rule["error"]:
                if term["kind"] != "feedback":
                    continue
                j = edge["dst"]
                proj = (e[term["source"]] @ self.p[term["via"]].T) * dact(self.states[j]["act"], pre[j])
                proj = proj.astype(F)
                if term["apply"] == "sum":
                    pending[ei] = proj
                else:
                    rate = self.sc[term["lr"]]
                    if term.get("decay") and rate != 0 and self.sc[term["decay"]] > 0:
                        self.p[edge["W"]] *= F(1) - self.sc[term["decay"]]
                    self.p[edge["W"]] += (rate / F(B)) * (proj.T @ self._source(edge, z))
        return pending

    def _update_weights(self, z: dict[str, np.ndarray], e: dict[str, np.ndarray], pending: dict[int, np.ndarray] | None = None) -> None:
        pending = pending or {}
        _, pre = self._forward(z)
        B = z[self.inp].shape[0]
        for ei, (ri, rule) in self.weight_rules.items():
            edge = self.spec["edges"][ei]
            j = edge["dst"]
            local = (e[j] * dact(self.states[j]["act"], pre[j])).astype(F)
            if ei in pending:
                local = local + pending[ei]
            self._opt_weights(ri, rule, edge, local, self._source(edge, z), B)
        for ri, r in self.psi_rules:
            if r["target"]["kind"] == "hebbian":
                src = e[r["target"]["source"]]
                self._opt_psi(ri, r, z[r["state"]], src, B)


    def _adam(self, key: tuple, t: int, param: np.ndarray, grad: np.ndarray, lr: np.floating, decay: np.floating) -> None:
        st = self.adam.setdefault(key, {"m": np.zeros_like(param), "v": np.zeros_like(param)})
        step = lr * np.sqrt(F(1) - ADAM_B2 ** F(t)) / (F(1) - ADAM_B1 ** F(t))
        st["m"] = ADAM_B1 * st["m"] + (F(1) - ADAM_B1) * grad
        st["v"] = ADAM_B2 * st["v"] + (F(1) - ADAM_B2) * grad * grad
        if decay:
            param -= (lr * decay) * param
        param -= step * st["m"] / (np.sqrt(st["v"]) + ADAM_EPS)

    def _count(self, key: tuple) -> int:
        self.steps[key] = self.steps.get(key, 0) + 1
        return self.steps[key]

    def _opt_weights(self, ri: int, rule: dict[str, Any], edge: dict[str, Any], local: np.ndarray, src: np.ndarray, B: int) -> None:
        opt = rule["opt"]
        lr = self.sc[opt["lr"]]
        decay = self.sc[opt["decay"]] if opt.get("decay") else F(0)
        W = self.p[edge["W"]]
        b = self.p[edge["b"]] if edge.get("b") else None
        if opt["kind"] == "sgd":
            if decay > 0:
                W *= F(1) - decay
            W += (lr / F(B)) * (local.T @ src)
            if b is not None:
                b += (lr / F(B)) * local.sum(axis=0)
            return
        t = self._count(("w", ri))  # one counter per update, shared by W and b
        self._adam(("W", ri), t, W, (-(local.T @ src)).astype(F), lr, decay if opt["kind"] == "adamw" else F(0))
        if b is not None:
            self._adam(("b", ri), t, b, (-local.sum(axis=0)).astype(F), lr, F(0))

    def _opt_psi(self, ri: int, r: dict[str, Any], z: np.ndarray, err: np.ndarray, B: int) -> None:
        opt = r["opt"]
        lr = self.sc[opt["lr"]]
        P = self.p[r["param"]]
        if opt["kind"] == "sgd":
            P += (lr / F(B)) * (z.T @ err)
            return
        decay = self.sc[opt["decay"]] if opt.get("decay") and opt["kind"] == "adamw" else F(0)
        self._adam(("psi", ri), self._count(("psi", ri)), P, (-(z.T @ err)).astype(F), lr, decay)


    def _chain_target(self, r: dict[str, Any]) -> np.ndarray:
        W = self.p[r["target"]["of"]]
        above = r["target"].get("above")
        return (W.T if above is None else W.T @ self.p[above]).astype(F)

    def _chain_update(self, r: dict[str, Any], exact: bool) -> None:
        eta = F(1) if exact else self.sc[r["target"]["rate"]]
        P = self.p[r["param"]]
        P += eta * (self._chain_target(r) - P)

    def seat_chain(self) -> None:
        """Put every chain Psi exactly on its target, top-down, so a Psi sees its upper neighbour's new value."""
        chain_rules = [r for _, r in self.psi_rules if r["target"]["kind"] == "chain"]
        for r in reversed(chain_rules):
            self._chain_update(r, exact=True)

    def _housekeeping(self, z: dict[str, np.ndarray]) -> None:
        self.samples += 1
        for job in self.spec.get("periodic", []):
            if self.samples % job["every"] == 0:
                rate = self.sc[job["rate"]]
                for name in job["params"]:
                    self.p[name] = orth_step(self.p[name], rate)
        self._carry(z)

    def _carry(self, z: dict[str, np.ndarray]) -> None:
        for e in self.spec["edges"]:
            if e["kind"] == "temporal":
                self.prev[e["src"]] = z[e["src"]].copy()

    def reset_stream(self) -> None:
        self.prev = {}


def orth_step(W: np.ndarray, rate: np.floating) -> np.ndarray:
    """One step on ||W^T W - I||^2 (tall W) or ||W W^T - I||^2 (wide W)."""
    if W.shape[0] >= W.shape[1]:
        g = W.T @ W - np.eye(W.shape[1], dtype=F)
        return (W - F(4) * rate * (W @ g)).astype(F)
    g = W @ W.T - np.eye(W.shape[0], dtype=F)
    return (W - F(4) * rate * (g @ W)).astype(F)
