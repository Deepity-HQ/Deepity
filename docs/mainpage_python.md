@mainpage pydeepity

Python bindings for [Deepity](../index.html), a Predictive Coding (PC)
neural network library. This page documents the `deepity` package (the
pure-Python layer users actually import, distributed on PyPI as
`pydeepity`), which wraps the compiled `deepity` extension module built from
Deepity's C++ engine.

For the underlying C++ API, see the [main Deepity documentation](../index.html).
For install/build instructions, see the
[GitHub README](https://github.com/Deepity-HQ/Deepity#readme).

@section py_quickstart Quick Start

```python
import numpy as np
import deepity as dy

net = dy.GraphFullPCN(
    dy.Linear(2, 16), dy.TanH(),
    dy.Linear(16, 1),
    batch_size=4,
).configure(learning_rate=0.1, inference_rate=0.1, feedback_rate=0.1, lmbda=0.0, seed=0)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

for _ in range(3000):
    net.train_step(X, Y, inference_steps=20)

print(net.predict(X))
```

@section py_networks Networks

Each class compiles a graph and exposes a common `configure()` / `train_step()` / `predict()` /
`fit()` surface. `Graph` itself is the general builder.

- @ref deepity.graph.Graph "Graph": the general builder, see [Building a network with Graph](graph-model.md)
- @ref deepity.GraphFullPCN.GraphFullPCN "GraphFullPCN": direct feedback plus opt-in muPC scaling,
  residual connections, iPC, ePC, momentum and cross-entropy, every extra OFF by default
- @ref deepity.GraphSimplePCN.GraphSimplePCN "GraphSimplePCN": plain Gaussian energy, no feedback weights
- @ref deepity.GraphSequentialPCN.GraphSequentialPCN "GraphSequentialPCN": sequential layer updates
- @ref deepity.GraphDKPPCN.GraphDKPPCN "GraphDKPPCN": Direct Kolen-Pollack feedback with a feedback step before settling
- @ref deepity.GraphGaussSeidelPCN.GraphGaussSeidelPCN "GraphGaussSeidelPCN": sequential layer sweeps
- @ref deepity.GraphConvolutionalPCN.GraphConvolutionalPCN "GraphConvolutionalPCN" /
  @ref deepity.GraphSimpleConvolutionalPCN.GraphSimpleConvolutionalPCN "GraphSimpleConvolutionalPCN": convolutional

Saved models load with `GraphNetwork.load(path, batch_size, device)`.

@section py_layers Architecture Building Blocks

Passed positionally to a layer-list network's constructor to describe its
architecture:

- @ref deepity.layer.Linear "Linear": a weighted layer
- @ref deepity.layer.Activation "Activation" and its concrete subclasses
  (@ref deepity.layer.Sigmoid "Sigmoid", @ref deepity.layer.TanH "TanH",
  @ref deepity.layer.ReLU "ReLU", @ref deepity.layer.GeLU "GeLU")
- @ref deepity.layer.Convolution "Convolution"

@section py_backend Backend Module

`deepity._backend.dy` is the raw compiled nanobind extension; everything
in @ref py_networks and @ref py_layers above wraps it. A handful of
standalone utilities are re-exported directly, with no wrapper class:
`StreamAlignedBatcher`, `get_l2_cache_bytes`, `auto_batch_size`,
`dynamic_thread`, the `omp_*` thread-count queries, `randomize` (fills a
numpy array in place with Deepity's own CPU/GPU RNG, so a project can seed
weights/data without a separate randomization dependency), and the
in-place SIMD activation functions
(`relu`/`drelu`/`tanh`/`dtanh`/`sigmoid`/`dsigmoid`).

@section py_elsewhere Elsewhere

- [Deepity C++ API reference](../index.html)
- [GitHub README](https://github.com/Deepity-HQ/Deepity#readme)
