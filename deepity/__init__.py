"""pydeepity: Python bindings for Deepity, a predictive-coding neural
network library. Import network classes (e.g. `FullPCN`, `SimplePCN`)
and architecture building blocks (`Linear`, `ReLU`, `Convolution`, ...)
directly from `deepity`."""

import os
from importlib.metadata import PackageNotFoundError, version

# OpenMP reads these once, when the compiled module loads. One thread per core, packed together,
# beat the OS's own placement by 20-35% on a hybrid CPU. A value the user set still wins.
os.environ.setdefault("OMP_PLACES", "cores")
os.environ.setdefault("OMP_PROC_BIND", "close")

try:
    # Reads the installed distribution's metadata (pyproject.toml's
    # [project] name/version) rather than duplicating it here, where it's
    # guaranteed to drift -- see git history for this line.
    __version__ = version("pydeepity")
except PackageNotFoundError:
    # Not installed as a distribution -- e.g. build.py's local dev flow,
    # which points PYTHONPATH straight at the build output with no pip
    # install step, so no dist-info metadata exists to read.
    __version__ = "0+unknown"

# Networks
from .SequentialPCN import SequentialPCN
from .SimplePCN import SimplePCN
from .ConvolutionalPCN import ConvolutionalPCN
from .SimpleConvolutionalPCN import SimpleConvolutionalPCN
from .GaussSeidelPCN import GaussSeidelPCN
from .DKPPCN import DKPPCN
from .FullPCN import FullPCN

# Model files
from ._export import export_onnx
from ._serialization import load, read_card, read_tensors, resume, write_tensors
from ._backend import dy as _dy

# Architecture
from .layer import (
    Layer,
    Linear,
    Activation,
    Sigmoid,
    TanH,
    ReLU,
    GeLU,
    Convolution,
)

# Backend
from ._backend import dy

# Graph model: networks built from State/Edge objects (docs/graph-model.md)
from .graph import Graph, Model as GraphNetwork, SGD, Adam, AdamW
from .GraphConvolutionalPCN import GraphConvolutionalPCN
from .GraphDKPPCN import GraphDKPPCN
from .GraphFullPCN import GraphFullPCN
from .GraphGaussSeidelPCN import GraphGaussSeidelPCN
from .GraphSimpleConvolutionalPCN import GraphSimpleConvolutionalPCN
from .GraphSequentialPCN import GraphSequentialPCN
from .GraphSimplePCN import GraphSimplePCN
GraphModel = dy.GraphModel
register_optimizer = dy.register_optimizer
register_periodic = dy.register_periodic
register_settle = dy.register_settle
register_precision = dy.register_precision

# Backend utilities
StreamAlignedBatcher = dy.StreamAlignedBatcher

get_l2_cache_bytes = dy.get_l2_cache_bytes
auto_batch_size = dy.auto_batch_size
dynamic_thread = dy.dynamic_thread
omp_max_threads = dy.omp_max_threads
omp_num_procs = dy.omp_num_procs
randomize = dy.randomize

# In-place SIMD activation functions
relu = dy.relu
drelu = dy.drelu
tanh = dy.tanh
dtanh = dy.dtanh
sigmoid = dy.sigmoid
dsigmoid = dy.dsigmoid


__all__ = [
    "GraphConvolutionalPCN",
    "GraphDKPPCN",
    "GraphFullPCN",
    "GraphGaussSeidelPCN",
    "GraphSimpleConvolutionalPCN",
    "GraphSequentialPCN",
    "GraphSimplePCN",
    "Graph",
    "GraphNetwork",
    "SGD",
    "Adam",
    "AdamW",
    "GraphModel",
    "register_optimizer",
    "register_periodic",
    "register_settle",
    "register_precision",
    "export_onnx",
    "read_card",
    "read_tensors",
    "write_tensors",
    # Model files
    "load",
    "resume",
    # Networks
    "SequentialPCN",
    "SimplePCN",
    "ConvolutionalPCN",
    "SimpleConvolutionalPCN",
    "GaussSeidelPCN",
    "DKPPCN",
    "FullPCN",

    # Architecture
    "Layer",
    "Linear",
    "Activation",
    "Sigmoid",
    "TanH",
    "ReLU",
    "GeLU",
    "Convolution",

    # Backend
    "dy",

    # Backend utilities
    "StreamAlignedBatcher",
    "get_l2_cache_bytes",
    "auto_batch_size",
    "dynamic_thread",
    "omp_max_threads",
    "omp_num_procs",
    "randomize",

    # SIMD activation functions
    "relu",
    "drelu",
    "tanh",
    "dtanh",
    "sigmoid",
    "dsigmoid",
]
