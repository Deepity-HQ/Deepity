# Deepity model format

Status: graph format 1, implemented. A model saved from a `Graph` network is one safetensors file
that holds the graph, its weights and, when saved trainable, the state to continue training.

## Goals

- A model is one file that can be moved between machines, paused and resumed.
- Loading needs no hand-built architecture: the file describes it.
- Readable by the stock `safetensors` library in any language, with zero-copy mmap.
- Safe to load from an untrusted source.

## Container

The container is the safetensors format, unchanged:

1. 8 bytes: little-endian `u64` header size `N`.
2. `N` bytes: UTF-8 JSON header, padded with trailing spaces so `8 + N` is a multiple of 64.
3. Tensor data, back to back with no gaps (stock safetensors rejects gaps). The header's
   `data_offsets` are relative to the end of the header. The writer orders tensors by decreasing
   element size, so every tensor starts at a multiple of its own element size, and the data
   region starts on a 64-byte boundary. Readers do not require alignment.

Tensor entries in the JSON header use the standard keys: `dtype`, `shape`, `data_offsets`.
`__metadata__` is a string-to-string map, as safetensors requires.

## Metadata keys (`__metadata__`)

All values are strings. Deepity keys are prefixed `deepity.`.

| Key | Value |
|---|---|
| `deepity.graph_format` | `"1"`. Bumped only for incompatible changes. |
| `deepity.graph` | JSON: the graph spec (states, edges, rules, optimizer, scalars). A run-only file leaves out the rules, periodic jobs and the params only they use. |
| `deepity.graph_hash` | Hash of the `deepity.graph` text, checked on load so an edited spec is refused. |
| `deepity.runtime` | Trainable files only. JSON with the counters and the step count. |
| `deepity.content_blake3` | Optional hex hash of the data region. |
| `deepity.dtypes` | Optional JSON map from tensor name to logical dtype, for non-standard types. |
| `deepity.card` | Optional model card, see below. |

Readers ignore unknown `deepity.*` keys, unknown tensors, and unknown fields inside the JSON
values. A `graph_format` newer than the reader's is an error naming both versions. What can still
fail is a spec this build cannot construct, such as a rule name it has not registered; the error
names it. The version is bumped for any change an older reader could not safely ignore.

`net.save(path, trainable=True)` writes everything; `trainable=False` writes a run-only file.
`GraphNetwork.load(path, batch_size, device)` rebuilds the model for a batch size and device.

## Tensor names

- `param/{name}`: every parameter the graph declares (weights, biases, precisions, feedback
  matrices), `F32`, shaped as the spec says. A run-only file keeps only the params its edges use.
- `state/{name}`: belief and error state that predictions need.
- Other slot names (optimizer moments, counters) appear only in trainable files.

Names come from the graph, not from a layer index, so the same spec always produces the same names.

## Layout rules

- Row-major, little-endian on disk.
- `shape` is the logical shape. Padded rows are never stored.
- Dense weight: `[out, in]`. Convolution weight: `[outChannels, inChannels * kH * kW]`.

## Dtypes

Every dtype is a row in the registry (`include/deepity/io/DType.h`): a logical name, a block of
`elementsPerBlock` elements that takes `bytesPerBlock` bytes on disk, and a storage dtype.

- **Standard** types (`F64 F32 F16 BF16 I64 I32 I16 I8 U64 U32 U16 U8 BOOL`) store as themselves,
  one element per block, in the header's own dtype.
- **Packed** types store as a 1-D `U8` tensor of whole blocks, with the logical dtype and shape in
  `deepity.dtypes`, a JSON object `{"<tensor>": {"dtype": "FP4_E2M1", "shape": [7]}}`. Stock
  readers see opaque bytes and open the file; only Deepity interprets them. The last block is
  zero padded.
- Defined packed types: `FP4_E2M1`, `POSIT4_0`, `POSIT4_1`, `POSIT4_2`. Two 4-bit codes per byte
  (a 2-element block of 1 byte), the first element in the low nibble. In memory each code takes a
  byte.
- A reader validates the overlay against the header: the tensor exists, is stored as 1-D `U8`, the
  logical dtype is a packed type it knows, and the byte count equals the block arithmetic for the
  logical shape. Anything else is rejected.
- A new block type is one registry row plus its codec.
- Files from 0.1.0a8 that wrote these names directly as header dtypes (one byte per element) still
  load.

## Byte order

Files are little endian, always: the 8-byte header length, the tensor data and the hash. The
container code (`SafeTensorsReader`/`Writer`) swaps each multi-byte element of a standard dtype on
write and on read on a big-endian host; packed types and single bytes need no swap, and a mapped
file gives no zero-copy view of a tensor that would need swapping. The content hash covers the bytes
as stored, so it is the same on every host.

**Big-endian hosts are not supported yet.** The swap logic is tested by simulating such a host
(`SimulateBigEndianHost()`, which must write byte-identical files, single and sharded, and read them
back swapped), but one part reads little-endian data in host order and is unfinished: BLAKE3
(`Blake3.cpp` refuses to compile on a big-endian target).
Making it correct needs byte-swapped loads and a real big-endian machine or emulator to test on.

## Validation (every reader)

- Header size is capped (suggested 16 MiB) and checked against the file size.
- Every `data_offsets` range lies inside the file, ranges do not overlap, and offsets are in order.
- `prod(shape) * dtype size` equals the byte length of each tensor.
- dtype is on an allow-list; unknown dtypes are an error, not a guess.
- A tensor the graph needs but the file lacks, or one with the wrong size, is an error that names it.

## Compatibility

- Format versions are integers. A reader supports every version up to its own.
- Golden files for each version live in `tests/data/` and are loaded by CI on every build:
  `golden_v1.safetensors` (container), and `golden_v1_dtypes.safetensors` (one tensor for every dtype,
  exact bytes checked). Regenerate with
  `SafeTensorsVerify --write-golden <path>` or `--write-golden-dtypes <path>`, only on a deliberate
  format change.

## Sharding

A large model may be split across files with an index, as Hugging Face does. `deepity convert` (and `deepity.convert`) writes `<stem>-00001-of-0000N.safetensors` files plus
`<stem>.safetensors.index.json` when the destination ends in `.safetensors.index.json` (default 2 GiB
per shard).

```json
{"metadata": {"total_size": 123456, "shard_count": 4},
 "weight_map": {"layers.0.weight": "m-00001-of-00004.safetensors", "...": "..."}}
```

- A single file is always a valid model. The index is optional and lives next to the shards.
- Tensor names never encode the shard. Readers resolve names through `weight_map`.
- Every shard is a complete safetensors file with the full `deepity.*` metadata and its own
  `deepity.content_blake3`, so a shard also opens alone in a stock reader.
- Shards fill in tensor order and close when the next tensor would pass the size limit. A tensor
  larger than the limit gets a shard of its own.
- Shards are written first and the index last, each atomically, so an index never names a missing
  shard. Converting again over an old set does not delete shards the new set no longer uses.
- A reader opens a path ending in `.index.json` as one logical file. It rejects a shard name that
  is not a plain file name beside the index, a tensor present in a different shard than the index
  says, an indexed tensor that no shard holds, and an index with no tensors.

## Model card (`deepity.card`)

A JSON object of plain values the author chooses, at most 64 KiB, for example
`{"license": "MIT", "description": "..."}`. `deepity.read_card(path)` returns it, or `{}` when the
file has none. No Python call writes one yet. No field is required and readers ignore ones they do not know.

## Command line

```
deepity inspect model.safetensors [--json] [--no-verify]
deepity convert model.safetensors model.safetensors.index.json --max-shard-size 500MB
```

`inspect` validates the file (hash included unless `--no-verify`) and prints the graph, card,
metadata and a tensor table. `convert` converts between a single safetensors file and a shard set, or strips a checkpoint down to an
inference file (`--inference`).

## Plain tensor files

`deepity.write_tensors` and `deepity.read_tensors` use the same container for arbitrary numpy data
with no model attached (no `deepity.kind`, only the metadata you pass and the content hash).
Supported: float16/32/64, int8..64, uint8..64 and bool (stored as `BOOL`, one byte).

## Memory mapping

`SafeTensorsReader` maps the file by default and falls back to buffered reads. `Bytes(entry)`
gives a zero-copy pointer and `Mapping(entry)` an owner that keeps it valid, which is how
`deepity.read_tensors` returns read-only numpy views. Truncating a mapped file while it is open
can crash the reader, as with any mmap; write models by replacing the file, as `save` does.

On Windows a mapped file cannot be replaced or deleted at all, so saving over a path whose tensors are still
viewed (for example an array from `read_tensors`) fails with an error that says so. Drop the arrays, or pass
`mmap=False` to `read_tensors`, before overwriting the file.

## Hash

`deepity.content_blake3` is optional and written by default. It is the BLAKE3 hash (32 bytes) of the
data region (every byte after the header), as lowercase hex. Loaders verify it when present, and offer a flag to skip verification for
trusted local files. (Decided 2026-11-14; SHA-256 replaced by BLAKE3 on 2026-11-17 for speed. Files with a
`deepity.content_sha256` key from drafts are not supported.)

## Load speed

Measured with `experiments/benchmark_model_io.py 512` on an OSC Ascend node (a0104), 2026-11-18: one
512 MiB file of 8 float32 tensors, a full load that touches every byte, best of 5, warm page cache.
Cold-disk loads will be slower. Reproduce with
`OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 uv run --with safetensors python experiments/benchmark_model_io.py 512`.

| Load | Time | Throughput |
|---|---|---|
| Deepity file, mmap, verify off | 101.6 ms | 5.28 GB/s |
| `deepity.read_tensors`, mmap, verify off | 115.1 ms | 4.66 GB/s |
| `safetensors.numpy.load_file` | 189.2 ms | 2.84 GB/s |
| `deepity.read_tensors`, copy, verify off | 201.2 ms | 2.67 GB/s |
| Deepity file, mmap, verify on (BLAKE3) | 334.7 ms | 1.60 GB/s |
| `np.load` (`.npz`) | 356.1 ms | 1.51 GB/s |

Mapping makes a load about 1.7 times faster than stock safetensors, and the copying path is on par with it.
Checking the BLAKE3 hash adds about 230 ms here (roughly 2.2 GB/s of hashing), so pass the skip-verification
flag for a trusted local file when load time matters. The direct-to-device CUDA load is not in this table
because the script does not time it yet.
