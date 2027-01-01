"""Tensor-file helpers (see docs/model-format.md). Weights never pass through Python: C++ writes and reads them."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from ._backend import dy


def as_path(path: Any) -> str:
    """`path` as a string, so a `pathlib.Path` works wherever a file name does."""
    return os.fspath(path)


def read_tensors(path: Any, verify_hash: bool = True, mmap: bool = True) -> dict[str, Any]:
    """Reads every tensor of a safetensors file or shard index as numpy arrays. Zero-copy when mapped."""
    return dy.read_tensors(as_path(path), verify_hash, mmap)


def read_card(path: str) -> dict[str, Any]:
    """The model card stored in a model file (path, URL or bytes), or `{}` if it has none."""
    return json.loads(dy.read_model_metadata(as_path(path)).get("deepity.card", "{}"))


INDEX_SUFFIX = ".safetensors.index.json"
DEFAULT_SHARD_BYTES = 2 << 30


def shard_bytes(path: str, requested: Optional[int]) -> int:
    """0 for a single file; otherwise the shard size limit. An index path shards by default."""
    if requested is not None and requested <= 0:
        raise ValueError("max_shard_bytes must be a positive number of bytes.")
    if str(path).endswith(INDEX_SUFFIX):
        return requested if requested is not None else DEFAULT_SHARD_BYTES
    if requested is not None:
        raise ValueError(f"max_shard_bytes needs a path ending in {INDEX_SUFFIX}, got {path!r}.")
    return 0


def write_tensors(
    path: str,
    tensors: dict[str, Any],
    metadata: Optional[dict[str, str]] = None,
    max_shard_bytes: Optional[int] = None,
) -> None:
    """Writes a dict of numpy arrays to a safetensors file in one call, with a content hash.
    A path ending in `.safetensors.index.json` shards it (see `net.save`). `metadata` is a
    string-to-string dict; keys starting with `deepity.` are reserved. Readable by any safetensors
    reader and by `deepity.read_tensors`."""
    bad = [k for k in (metadata or {}) if k.startswith("deepity.")]
    if bad:
        raise ValueError(f"Metadata keys {bad} are reserved for Deepity.")
    import numpy as np

    arrays = {name: np.asarray(value, order="C") for name, value in tensors.items()}
    dy.write_tensors(path, arrays, metadata or {}, shard_bytes(path, max_shard_bytes))
