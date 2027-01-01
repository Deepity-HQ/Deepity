@mainpage Deepity

Deepity is a Predictive Coding (PC) library engineered from the ground up for
zero-overhead, ultra-low-variance inference and learning. It is aggressively
CPU-optimized to extract maximum throughput from modern hardware, with a CUDA
backend currently in development.

This page is the entry point into the **API reference**. For build
instructions, benchmarks, and contribution guidelines, see the
[GitHub README](https://github.com/Deepity-HQ/Deepity#readme).

@section overview Overview

Deepity implements Predictive Coding Networks (PCNs) as an alternative to
standard backpropagation-based training. The library is written in C++20,
uses custom AVX2/AVX-512 SIMD kernels for activation functions, and packs
layer buffers into a single contiguous memory arena for cache locality. A
`nanobind`-based Python extension (`deepity`, distributed on PyPI as
`pydeepity`) exposes the same native
engine to Python with negligible overhead.

@section quickstart Quick Start

Networks are built from a graph of states and edges in Python, and the engine compiles it for a batch
size and a device (CPU or CUDA). See [Building a network with Graph](graph-model.md) for the full
tour.

@code{.py}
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
@endcode

The layer-list classes (`GraphFullPCN`, `GraphSimplePCN` and the others) build a graph from a list of
layers. See the [pydeepity API reference](python/index.html).

@section architecture Core Architecture

- @ref Deep::graph::GraphModel "GraphModel": the compiled model. A spec is lowered to an op list and run on the
  CPU or CUDA backend, with CUDA graph capture on GPU.
- @ref Deep::IComputeBackend "IComputeBackend": the kernel interface both backends implement (GEMM, activations,
  convolution, optimizer steps).

@subsection architecture_support Supporting Components

- @ref Deep::MemoryArena "MemoryArena": contiguous buffer allocation for model state
- @ref Deep::StreamAlignedBatcher "StreamAlignedBatcher": batch alignment for SIMD kernels
- @ref Deep::Im2Col "Im2Col": convolution lowering
- @ref Deep::io::SafeTensorsReader "SafeTensorsReader" / @ref Deep::io::SafeTensorsWriter "SafeTensorsWriter": the model file container
  (see the [model format](model-format.md))
- Activation functions (Elliot Sigmoid approximation, vectorized ReLU):
  see `Activations.h`

@section performance Performance

Deepity's custom SIMD micro-kernels, 64-byte-aligned buffers, and
contiguous memory arena sustain ~690 GFLOPS/s on a full PC train step
(a simple network, 784-512-256-64-10, batch 256, T=20),
and 487.5s/98.21% on the full MNIST benchmark -- see the
[README](https://github.com/Deepity-HQ/Deepity#performance--benchmarks) for
the exact commands and FLOP accounting.

@section roadmap Roadmap

- [x] SIMD micro-kernels (AVX2/AVX-512 Padé approximations)
- [x] Contiguous flat-memory buffers
- [x] Graph model: one engine for every network, compiled for CPU or CUDA
- [x] Python bindings (nanobind + NumPy support)
- [x] API reference documentation (Doxygen)
- [x] Multithreading and Precision Metrics
- [x] Memory Arena Contiguity
- [x] File IO Support (safetensors, see the model format page)
- [x] CUDA accelerated engine (GPU GEMM operations for massive scales),
  packaged into the PyPI wheels via the `cuda` extra
- [ ] Java port

@section elsewhere Elsewhere

- [pydeepity API reference](python/index.html): the Python
  package's own class docs
- [GitHub README](https://github.com/Deepity-HQ/Deepity#readme): install,
  build (`build.py`), and benchmark details
- [CONTRIBUTING.md](https://github.com/Deepity-HQ/Deepity/blob/main/CONTRIBUTING.md)
