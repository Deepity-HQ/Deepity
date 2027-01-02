"""pydeepity: Python bindings for Deepity, a predictive-coding neural
network library. Import network classes (e.g. `FullPCN`, `SimplePCN`)
and architecture building blocks (`Linear`, `ReLU`, `Convolution`, ...)
directly from `deepity`."""

import os
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import PackageNotFoundError, version


def _links_intel_openmp() -> bool:
    """True when the compiled module is built against MKL, which brings Intel's OpenMP runtime."""
    here = os.path.dirname(os.path.abspath(__file__))
    for suffix in EXTENSION_SUFFIXES:
        path = os.path.join(here, "deepity" + suffix)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return b"libiomp5" in f.read(4 << 20)
    return False


# OpenMP reads these once, when the compiled module loads, and a value the user set still wins. With
# libgomp, one thread per core packed together beat the OS's placement by 20-35% on a hybrid CPU. An MKL
# build runs Intel's runtime next to libgomp, and both pin to the same cores: 2.3x slower, so it stays unpinned.
if not _links_intel_openmp():
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")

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

# Tensor files
from ._serialization import read_card, read_tensors, write_tensors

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
from .ConvolutionalPCN import ConvolutionalPCN
from .DKPPCN import DKPPCN
from .FullPCN import FullPCN
from .GaussSeidelPCN import GaussSeidelPCN
from .SimpleConvolutionalPCN import SimpleConvolutionalPCN
from .SequentialPCN import SequentialPCN
from .SimplePCN import SimplePCN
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
    "ConvolutionalPCN",
    "DKPPCN",
    "FullPCN",
    "GaussSeidelPCN",
    "SimpleConvolutionalPCN",
    "SequentialPCN",
    "SimplePCN",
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
    "read_card",
    "read_tensors",
    "write_tensors",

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
