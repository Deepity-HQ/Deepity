# Building a network with Graph

A network is a graph of states (beliefs) joined by edges (predictions). You make the states, connect
them, and compile for a batch size. The library handles the rest: parameter names and shapes,
initial weights, one learning rule per edge, and CPU or CUDA execution.

```python
import numpy as np
import deepity as dp

g = dp.Graph(inference_rate=0.1)
x = g.input(2)
h = g.hidden(16, "tanh")
y = g.output(1, loss="mse")
g.connect(x, h)
g.connect(h, y)

model = g.compile(batch_size=4, optimizer=dp.SGD(lr=0.1))

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)
for _ in range(3000):
    model.train_step(X, Y, inference_steps=20)
print(model.predict(X))
```

Python API: `deepity.Graph`, `deepity.SGD`, `Adam`, `AdamW`, and `deepity.GraphNetwork` (what `compile`
returns). Everything has a docstring, so `help(dp.Graph)` shows the options. Mistakes raise `ValueError`
when you make the object, not when you compile.

## The pieces

| Call                                                                                    | What it makes                                                                                                                                                                                         |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `g.input(width)`                                                                        | The state that holds the data. Make it first.                                                                                                                                                         |
| `g.hidden(width, act, precision=None, belief_act=False)` | A hidden state. `act` is `linear`, `relu`, `tanh`, `sigmoid`, `gelu` or `hard_tanh`. `precision` is the learning rate of a learned per-unit error weight. `belief_act=True` applies `act` to the belief instead: edges out of the state read `act(z)` and the prediction into it is linear. |
| `g.output(width, act, loss="mse" or "ce")`                                              | The state that holds the target. Make it last.                                                                                                                                                        |
| `g.connect(src, dst, residual=False)`                                                   | A dense edge. A residual edge also adds `src` to the prediction and needs equal widths.                                                                                                               |
| `g.conv(src, dst, shape=(c, h, w), kernel, out_channels, stride, padding, pool)`        | A convolution edge, optionally max-pooled. The widths are checked against the geometry.                                                                                                               |
| `g.feedback(output, mode="step" or "sum", rate, target="hebbian", "chain" or "shared")` | Direct feedback: the output error goes straight to every hidden state through a learned matrix. `chain` is DFP, `shared` makes the hidden states read the top one's matrix. Dense edges only.         |
| `g.mu_pc()`                                                                             | muPC scaling for a chain of dense edges: sets each edge's scale (`d_in^-1/2` first, `1/N` last, `(N L)^-1/2` between) and starts the weights at unit variance. Call it after the edges are connected. |
| `g.momentum(beta)`                                                                      | Smooths the settling update of the hidden states, `v = beta v + (1 - beta) g`. Not with ePC.                                                                                                          |
| `g.center_weights()`                                                                    | Subtracts each weight row's mean after every training step. Not with iPC.                                                                                                                             |
| `g.start_from_zero()` | Hidden beliefs start each batch at zero instead of at the forward prediction. |
| `g.update_from_last_step()` | The weights learn from the errors and activations of the last settling step, before its belief update. Not with iPC or ePC. |
| `Graph(inference_rate, ipc=False, epc=False)`                                           | The settling loop. `ipc` and `epc` cannot both be on.                                                                                                                                                 |
| `g.compile(batch_size, optimizer, device="cpu", seed=0)`                                | Compiles for a fixed batch size and initialises the weights.                                                                                                                                          |

The batch size is fixed at compile time, so every `train_step` and `predict` takes exactly that many rows.
Arrays are float32 and `[batch, width]`. A wrong size raises `ValueError` and names both sizes.

Set `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0` before running on CPU, or it is very slow.

## Model

`compile` returns a `GraphNetwork` with `train_step`, `predict`, `set_learning_rate`, `save` and
`GraphNetwork.load(path, batch_size)`. Its `raw` attribute is the underlying `GraphModel`, which has
`get_param`, `set_param`, `set_scalar` and a per-phase `report()`.

## The layer-list constructor

`deepity.GraphFullPCN` takes the same layer list as `FullPCN` and builds a `Graph` from it:

```python
net = dp.GraphFullPCN(dp.Linear(2, 16), dp.TanH(), dp.Linear(16, 1), batch_size=4)
net.configure(learning_rate=0.1, feedback_rate=1e-2, lmbda=0.0)
net.fit(X, Y, epochs=30, inference_steps=20)
net.predict(X)
```

It supports muPC scaling, residual connections, iPC, ePC, momentum, cross-entropy, weight centering,
SGD/Adam/AdamW, `feedback_through_optimizer` and CUDA. Bidirectional PC raises `NotImplementedError`.
`train_step` returns the energy of the final beliefs under the updated weights (see `g.track_energy()`), or
None when `configure(energy=False)` or the output is cross-entropy or ePC is on. Reading it waits for the step to
finish, so turn it off to keep a GPU run asynchronous.

`deepity.GraphSimplePCN` does the same for `SimplePCN`: plain Gaussian energy, no feedback weights, and
`train_step(X, Y, steps)`. A layer predicts the next as `W act(z) + b`, so an `Activation` after a `Linear`
applies to that layer's output belief, and the last layer is linear (an `Activation` after the last `Linear`
raises). Hidden beliefs start at zero and the weights learn from the last settling step, as in `SimplePCN`.
`predict` is one forward pass: the fixed point that `SimplePCN.predict` approaches as `steps` grows. It takes
`use_mu_pc_scaling`, `use_momentum`, `center_weights`, `use_cross_entropy` and the SGD/Adam/AdamW optimizers.
`set_mu_cache_threshold` and `fit_iavg` are not available.

`deepity.GraphSequentialPCN` does the same for `SequentialPCN`: every hidden state learns a per-unit error
precision (`precision_rate`), the weights learn from the last settling step, and `train_step(X, Y, steps)`
starts hidden beliefs at zero. `configure(projection=True)` starts them at the forward prediction and updates
the precisions first, which is `SequentialPCN.train_step_with_projection`; a network trains one way or the
other. `predict` is one forward pass. A precision that keeps learning can diverge on small problems such as
XOR, exactly as it does in `SequentialPCN`; `precision_rate=0.0` holds it at 1. `fit_iavg` is not available.

`deepity.GraphDKPPCN` does the same for `DKPPCN`: a feedback step runs before each settling loop
(`g.feedback(..., before_settle=True)`), with `psi_rule="kp"` or `"dfp"`, a separate `psi_optimizer` and
`psi_decay`. The batch size defaults to 64 as in `DKPPCN`, and `predict` is one forward pass.
The feedback matrices have no weight decay unless `g.feedback(decay=...)` sets one.

`deepity.GraphGaussSeidelPCN` does the same for `GaussSeidelPCN`: every edge below the output sends its error
back through a fixed random matrix instead of `W^T` (`g.connect(..., random_feedback=True)`), and the weights
learn from errors recomputed after the last belief update (`g.update_from_fresh_errors()`). The graph runs
`steps - 1` belief updates from a zero start, which is what `steps` Gauss-Seidel steps do, because the first
update has no error yet. `configure(projection=True)` starts at the forward prediction instead. `predict` is one
forward pass, and `train_step` returns the energy.

`deepity.GraphConvolutionalPCN(*layers, input_shape=(c, h, w), batch_size=...)` does the same for
`ConvolutionalPCN`: a stack of `Convolution` and `Activation` layers whose last convolution is the output, with
square or rectangular kernels. With `precision_rate > 0` every hidden state learns a per-unit error precision
after each step, from errors recomputed with the new weights (`train_step` then `update_precision()`; the graph
precision order is `after_refresh`). `projection=True` starts at the forward prediction. Weight centering works on
convolution weights, row per output channel. `predict` is one forward pass, which is what
`predict_with_projection` returns.

`deepity.GraphSimpleConvolutionalPCN` is the same without precision and with the SGD, Adam and AdamW
optimizers, for `SimpleConvolutionalPCN`.

### Energy

`g.track_energy()` (on by default in the layer-list classes) adds ops that sum `0.5 * sum((z - mu)^2)` over every
state but the input into a device scalar at the end of each training step. A state with a precision adds
`0.5 * sum(p * raw^2) - 0.5 * batch * sum(log p)`. `model.energy()` or `GraphModel.energy()` reads it. It is
measured on the final beliefs under the updated weights and costs one extra forward pass per step. It matches
`GaussSeidelPCN`, `FullPCN` without a feedback step and `SequentialPCN.train_step_with_projection` to 1e-4 relative
or better. `SimplePCN` measures before its last belief update, and `DKPPCN` sums over the settling steps, so those
differ; the convolutional nets differ by a few percent. A cross-entropy output and ePC have no readout yet.

## Learning rules the objects do not cover yet

Periodic jobs and custom optimizers are written against the
spec directly (see the appendix) and with `deepity.register_optimizer`, `register_periodic`,
`register_settle` and `register_precision`. Those take a Python function that runs once at compile time
and appends ops through a `Builder`, so a custom rule costs the same as a built-in one. The op list and a
worked momentum optimizer are in `docs/design/graph-runtime.md`, section 4.1.

## Appendix: the spec

`Graph.to_spec()` returns the dict the engine compiles, and `deepity.GraphModel(spec, batch_size)` takes
one directly. The dict is also what model files store. You only need it for the features above.

### Format

Every dict rejects keys it does not know, and the error lists the allowed ones.

| Key        | Meaning                                                                                                                                                    |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scalars`  | `{name: float}`. Rates and decays. Change one later with `set_scalar`, also under CUDA graph capture.                                                      |
| `states`   | Ordered list. The first is the input and the last the terminal state, the rest are hidden.                                                                 |
| `edges`    | A `predict` edge says `src` predicts `dst`. A `temporal` edge feeds the previous step's `src` into `dst`.                                                  |
| `params`   | `{name: shape}`. A dense `W` is `[dst width, src width]`, its `b` is `[dst width]`.                                                                        |
| `rules`    | One `weights` rule per edge to train, plus optional `psi` rules for direct feedback.                                                                       |
| `periodic` | Jobs that run every N steps: `orthogonality`, or `center_rows` (subtract each row's mean from the listed params).                                          |
| `settle`   | `{"ipc": bool, "epc": bool, "momentum": scalar name}`. Incremental or error-based PC, never both. `momentum` names the scalar holding beta (not with ePC). |
| `compat`   | Switches that reproduce a legacy network step for step (`stale_update`, `zero_start`, `fresh_errors`, `feedback_before_settle`).                                           |

#### States

`name`, `width`, `role` (`input`, `hidden`, `terminal`), `act` (`linear`, `relu`, `tanh`, `sigmoid`,
`gelu`, `hard_tanh`), and optionally:

- `loss` (terminal only): `mse` (default) or `ce`.
- `precision`: `{"kind": "diagonal", "rate": <scalar>, "order": "before_weights" | "after_weights" | "after_refresh"}`
  scales that state's error by a learned weight per unit.
- `belief_act` (hidden only): `true` applies `act` to the belief, so edges out of the state read `act(z)` and the
  prediction into it is linear. Needs the plain settle mode, and no residual, conv, temporal, feedback or
  precision rules around it.
- `pool`: `{"k_h", "k_w", "stride_h", "stride_w"}` max-pools a state predicted by convolution edges.

#### Edges

`kind`, `src`, `dst`, `W`, `b`, and optionally `scale` (muPC: the edge predicts `act(scale * W src + b)`),
`residual` (equal widths, adds `src` to the prediction), `back` (the name of a param shaped like `W`: the settling
step sends the error back through it instead of `W`, and nothing updates it) and
`conv`: `{in_c, in_h, in_w, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w}`. A conv `W` is
`[out_c, in_c, k_h, k_w]` and its `b` is `[out_c]`. A conv edge learns from its local error only.

#### Rules

A weights rule trains one edge:

```python
{"kind": "weights", "edge": 0,
 "error": [{"kind": "local"}],                    # add a feedback term for direct feedback
 "opt": {"kind": "adamw", "lr": "lr", "decay": "decay"}}
```

`opt.kind` is `sgd`, `adam`, `adamw`, or a name you registered. A feedback term is
`{"kind": "feedback", "via": "Psi1", "source": "y", "apply": "sgd" | "sum", "lr": ..., "decay": ...}`.
A psi rule is `{"kind": "psi", "param": "Psi1", "state": "h", "target": {"kind": "hebbian", "source": "y"}, "opt": {...}}`
and its target kind is `hebbian`, `chain`, `fixed` or `alias`.

## Checking a model against a reference

Two numbers settle most questions: the same spec on CPU and CUDA, and the model against the network it
replaces. Set both sides to the same weights with `set_param` (legacy side: `set_weights`, `set_biases`),
run the same batches, and compare `get_param` after N steps. `rework/compare_learning.py` and the
`tests/pyGraph*Verify.py` scripts do exactly this and are the best examples of the pattern.
