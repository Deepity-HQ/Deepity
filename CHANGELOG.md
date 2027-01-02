# Changelog

All notable changes to Deepity will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
once versioned releases begin (see [Versioning](#versioning) below).

Changes prior to the introduction of this file were not formally tracked;
history effectively begins at `[Unreleased]` below. See the git log for
earlier history.

## [Unreleased]

### Added

- `SimplePCN.configure(projection=True)` starts every batch from the forward prediction. An Activation after the last Linear is the output activation (MSE only), and `dist="uniform(low,high)"` or `"normal(mean,std)"` redraws every weight matrix but the output layer's.

### Changed

- Every network is now a `Graph` compiled to a `GraphModel`. `FullPCN`, `SimplePCN`, `SequentialPCN`, `DKPPCN`, `GaussSeidelPCN`, `ConvolutionalPCN` and `SimpleConvolutionalPCN` keep their layer lists and `configure()` calls. Saved models load with `GraphNetwork.load(path, batch_size, device)`.
- The build no longer needs oneDNN or CUTLASS.
- On MKL builds, importing `deepity` no longer pins OpenMP threads or sets a passive wait policy. Both made training 1.4x to 2.3x slower there. Builds without MKL keep the old defaults.
- On the CPU backend, consecutive elementwise ops of the same length now run as one parallel loop over cache-sized chunks. A settle step of a 784-512-512-10 network at batch 250 takes 0.90 ms instead of 1.35 ms.
- On MKL builds, big products whose B operand is a weight are packed once before the settling loop and reused (`PackB`, `MatMulPackedB`). The error of a linear-prediction state is read in place instead of copied. MNIST 784-512-512-10, 100 epochs, batch 250, T=20 on an i7-12700H: 432.7 s, down from 766.6 s.

### Removed

- The hard-coded C++ layers and networks, their bindings, and the Python wrappers (`FullPCN`, `SimplePCN`, `SequentialPCN`, `DKPPCN`, `GaussSeidelPCN`, `ConvolutionalPCN`, `SimpleConvolutionalPCN`).
- `deepity.load`, `deepity.resume`, `deepity.export_onnx`, class-level `save`/`save_checkpoint`, DLPack interop for the old classes, bidirectional PC, `fit_iavg` and `set_mu_cache_threshold`.
- Unused backend methods (batched and grouped GEMM, the fused forward and state-update paths, the precision-weighted error functions), the Attention layers, the C++ benchmarks and profile tests, and the vendored `stb_image.h`.

## [0.1.0b1] - 2026-12-19

First beta. No library code changed since 0.1.0a9; this release adds the GPU checks that were the last open gaps, and the beta classifier.

### Added

- `tests/pyGpuBetaVerify.py`, run by `tests/cuda_model_io.slurm`: on a GPU it trains until the CUDA graph is recorded, then checks that a changed learning rate takes effect (rate 0 leaves the weights alone, restoring it trains again) on all seven wrapper classes, and that torch CUDA tensors give the same `predict` and `train_step` results as numpy on `FullPCN`. The torch part needs `INSTALL_TORCH=1 sbatch tests/cuda_model_io.slurm`. Both checks passed on an A100 (CUDA 12.6 build, torch 2.16 with CUDA 13.2). The script skips itself without a GPU, and `DEEPITY_TEST_DEVICE=cpu` runs its logic on the CPU.

### Known limits

- On CUDA, `Sum()` and the fused ops record a failed call and raise at the next `Synchronize()` or host copy, not at the call.
- After a CUDA error caught mid-`train_step`, the output layer can stay clamped to the last targets. Build a new network before predicting again.

## [0.1.0a9] - 2026-12-17

### Added

- `tests/pyDlpackVerify.py` covers DLPack input (#72): every wrapper class takes any object exporting `__dlpack__` (torch, JAX) and gives the same predictions and weights as numpy, including float64 input and read-only exports. It uses stand-in exporters, and real torch and JAX arrays when installed. CUDA-tensor input on `FullPCN` is still untested on a GPU.

- `configure()` can be called again on a built network, on every wrapper class (#103). Like `DKPPCN` already did, it keeps the layers and weights and applies the new settings (rates, lambda, optimizer, `center_weights`, `use_cross_entropy`; on `FullPCN` also iPC, ePC and momentum). It no longer raises "was already called". `FullPCN` raises a `ValueError` naming any setting that is baked in at compile time and would change (muPC scaling, residual connections, bPC). Call `randomize_weights(seed)` to reinitialize. No C++ change was needed, since only the settings were ever re-applied. `tests/pyReconfigureVerify.py` covers it.

- (Changed) The headers no longer include `<immintrin.h>` on non-x86 targets (#98). One guard, `utils/X86Intrinsics.h`, replaces seven direct includes, and the unused `hsum256_ps` and `hsum128_ps` helpers in `Optimize.h` are gone. Every intrinsic block was already behind an x86 feature macro with a scalar fallback, so x86 builds are unchanged. CI now builds and tests on arm64 (gcc, OpenBLAS, NEON; SVE targets are disabled until `Blake3.cpp` stops keeping arrays of Highway vectors, and oneDNN is off).

- `fit()` takes `seed` and `verbose` on every wrapper class (#103). Shuffling now uses its own generator, so `fit` no longer reads or advances the global numpy RNG, and `seed` makes a run repeatable. `verbose=False` silences the header and progress bars. `tests/pyFitArgsVerify.py` covers it.

- Softmax cross-entropy output error (#91) on every network family: `configure(use_cross_entropy=True)` and `set_use_cross_entropy()` on `SimplePCN`, `SequentialPCN`, `GaussSeidelPCN`, `SimpleConvolutionalPCN`, `ConvolutionalPCN` and the matching C++ networks (float and templated); `DKPPCN` and `FullPCN` already had it. The output error becomes `softmax(output) - target`, so the weight update is the exact cross-entropy gradient. On the precision-weighted classes (`ConvolutionalPCN`) the output layer's precision is held at 1 while it is on. `predict` still returns logits. The energy is a log-loss, not comparable with the squared-error one. Switching it now also invalidates captured CUDA graphs on every network (it did not on `FullPCN`, `DKPPCN` and the new ones). `tests/pyCrossEntropyVerify.py` checks the one-step gradient, learning and save/load for each family.

- CMake option `DEEPITY_BUILD_BENCHMARKS` (default ON). OFF skips fetching Google Benchmark and building `ActivationBenchmark`, `GflopsBenchmark` and `ReadmeBenchmark`. The Windows CI job turns it off.

- Bidirectional predictive coding (Oliviers, Tang and Bogacz, arXiv 2505.23415) as an opt-in `FullPCN` extra: `configure(use_bpc=True, bpc_alpha_gen=..., bpc_alpha_disc=..., bpc_input_activation=...)`. Every layer also learns top-down weights, so one network classifies (`predict`) and generates (`generate(labels)`). It replaces DKP feedback, is CPU float32/float64 only, and cannot combine with muPC scaling, residual connections, ePC or cross-entropy. Off by default: no extra buffers, no extra random draws, and model files are unchanged. `tests/tBidirectionalPCVerify.cpp` checks every weight and state gradient against finite differences.

- `SequentialPCN(..., device="cuda")`, and a `DiscriminativePCNetwork(batch_size, device)` binding. `tests/pyGpuCheckpointVerify.py` covers it (not yet run on a GPU).

- `tests/tFullConvPCNetworkModelIOCudaVerify.cpp`: a GPU checkpoint-resume check for `FullConvPCNetwork` (CUDA builds only, run by hand; not yet run on a GPU).

- `GaussSeidelPCN(..., device="cuda")` is exposed from Python, and `tests/pyGpuCheckpointVerify.py` covers it (not yet run on a GPU). `experiments/benchmark_model_io.py` also times `deepity.load` onto the CPU and, with CUDA, the GPU.

- Model file load speed benchmark results (512 MiB, OSC Ascend node) added to the README and `docs/model-format.md`: memory-mapped loads run at 5.28 GB/s, about 1.7x stock safetensors; BLAKE3 verification costs about 230 ms for 512 MiB.

- Loading onto a GPU copies each float tensor straight from the mapped file to the device, skipping a device-to-host copy and a host staging copy.

- Inference artifacts: `net.save(path, for_inference=True)` (`DKPPCN`, `FullPCN` and the mixin classes) leaves out the DKP feedback weights Psi, which `predict()` never reads, and marks the file `deepity.training_tensors = "omitted"`. `deepity convert SRC DST --inference` makes one from any model file or checkpoint, also dropping optimizer tensors and saved training state (a small DKPPCN checkpoint went from 2.6 MB to 0.8 MB). A plain `save()` is unchanged. A network loaded from such a file starts training again with a fresh Psi.

- The safetensors header length field is now written and read as explicit little endian, so the format does not depend on the host. Big-endian hosts are tested through a simulation (`SimulateBigEndianHost()`) of the byte-swap paths; BLAKE3 refuses to compile on a big-endian target instead of producing hashes nothing else can verify.

- Model files: `deepity.format_version` is now checked on every load path, not only metadata reads. A
  newer version is refused with both versions named, a malformed one is refused, and a missing one
  loads. Unknown metadata keys, tensors and JSON fields are ignored; a hyperparameter this version
  cannot take is dropped with a warning. A bad model description (unknown layer kind, missing field,
  malformed JSON) is an error that names the problem.
- Test fixture `tests/data/golden_v1_dtypes.safetensors`: one tensor for each of the 17 dtypes, with exact
  bytes checked. The Windows CI job now runs the file-format tests.

- `DKPPCN.configure(use_cross_entropy=...)` (and `set_use_cross_entropy()` on `DirectKPPCNetwork` / `DirectKPPCLayer`): the output error becomes softmax(output) - target instead of output - target, for both the output weights and the Psi feedback to hidden layers. Off by default, which leaves the existing behavior and memory layout unchanged. Float DKP family only.
- `DKPPCN.configure(psi_decay=...)` (and `set_psi_decay()` on `DirectKPPCNetwork` / `DirectKPPCLayer`): a decay applied to the direct feedback weights Psi alone, separate from `lmbda`, which keeps governing W. The default (`None`) keeps the previous behavior exactly: no decay on Psi under SGD, `lmbda` under AdamW. Only the float DKP family has it; `DirectKPPCNetworkT` / `DirectKPPCLayerT` do not yet.

- Self-describing model files for `DKPPCN` and `FullPCN`: `net.save(path)` stores the architecture, hyperparameters and default settling steps next to the weights, and `deepity.load(path)` rebuilds the network from the file alone. `predict()` now defaults to the model's `default_inference_steps` (1 for a new model; a loaded file restores its saved value). New `deepity.dy.read_model_metadata(path)` reads a file's metadata without loading weights, and every native network's `save()` accepts an optional `metadata` map.

- Training checkpoints for `DKPPCN` and `FullPCN` (CPU): `net.save_checkpoint(path, training_state)` stores the weights, Adam/AdamW moments and step counters plus any JSON dict you pass (epoch, step, RNG state), and `deepity.resume(path)` returns `(net, training_state)` ready to continue training bit-for-bit. In C++ it also works for `DirectKPPCNetworkT`, `FullConvPCNetwork`, `GaussSeidelPCNetwork(T)`, `DiscriminativePCNetwork` and `ConvPCNetwork` (no Python wrappers for those yet). In C++: `ModelIO::SaveCheckpoint` / `LoadCheckpoint`, backed by new `Layer::GetOptimizerStateDict()`, `GetOptimizerCounters()` and `SupportsCheckpoint()`. Other networks and GPU networks throw a clear error instead of writing a checkpoint that would not resume.

- `net.load_weights(path, strict=True, rename=None)` (C++: `ModelIO::LoadWeights`) loads weights from any safetensors file, such as one exported from another framework, mapping names with `rename` and reporting or rejecting names that do not line up.
- `deepity.inference` now records `mode` (`"iterative"`), and `deepity.load` rejects a mode it does not know.

- Model files are memory mapped on read by default, and `deepity.read_tensors(path)` returns every tensor as a numpy array in one call (zero-copy read-only views when mapped).
- Sharded models: `ModelIO::SaveSharded` and `SaveCheckpointSharded` split a model over several safetensors files with a `*.safetensors.index.json`; `Load`, `LoadCheckpoint` and `deepity.load` open the index path like a file. From Python, `net.save(path, max_shard_bytes=...)` and `save_checkpoint` shard when `path` ends in `.safetensors.index.json`.

- `deepity.write_tensors(path, {name: array}, metadata=None, max_shard_bytes=None)` writes numpy arrays to a safetensors file in one call, atomically and with a content hash, sharding when `path` ends in `.safetensors.index.json`.

- `deepity.export_onnx(net, path)` writes the forward path of a dense or convolutional network (the prediction with zero settling steps) as an ONNX model with a dynamic batch size; needs the optional `onnx` package.

- `deepity inspect FILE` and `deepity convert SRC DST` (also `python -m deepity`): validate and describe a safetensors file or shard set, and convert between them (shards in either direction, dtypes and metadata kept; `--inference` strips a checkpoint down to an inference file).
- Model cards: set `net.card = {"license": ..., "description": ..., "metrics": ...}` before saving; it is stored as `deepity.card`, restored by `deepity.load` and shown by `inspect`. `deepity.read_card(path)` reads it.
- `FormatFuzz` test: seeded mutation fuzzing of the safetensors and shard index parsers.
- `-DDEEPITY_BUILD_FUZZ=ON` adds `FormatFuzzSanitized` (the mutation fuzzer under ASan and UBSan, run by ctest and CI) and, with clang or icpx, `FuzzFormats`, a libFuzzer target for the two parsers.
- `SECURITY.md` explains what loading an untrusted model does and does not guarantee.

- `SimplePCNetwork`, `SimpleConvPCNetwork` and their `T` forms can now save, load and write resumable checkpoints (CPU backends; a GPU Simple network refuses with an error).

- `ConvPCNetworkT` and `FullConvPCNetworkT` can now save, load and write resumable checkpoints, so every network class has a state dict. `Load` also rebuilds the cached log-precision of layers that keep one (the conv and discriminative layers) from the loaded p.

- `SimplePCN`, `SimpleConvolutionalPCN`, `GaussSeidelPCN`, `SequentialPCN` and `ConvolutionalPCN` now have the self-describing `save`, `save_checkpoint`, `load_checkpoint` and `load_weights` that `DKPPCN` and `FullPCN` have, so `deepity.load` and `deepity.resume` rebuild them from a file. `SequentialPCN.save` now writes a model file, not a directory.

- GPU networks can write and load weights and checkpoints: layers expose `DeviceStateBackend()` and `ModelIO` stages device tensors and Adam step counters through the backend (`CopyCounterToHost`/`CopyCounterFromHost` are new). Untested on a GPU so far. Simple networks on a GPU no longer return an empty state dict.

### Changed

- `fit()` uses one signature everywhere (#103): the step count is `inference_steps` (default 1), as on `FullPCN` and `DKPPCN`. Positional calls are unchanged. The old `steps=` keyword on `SimplePCN`, `SequentialPCN`, `GaussSeidelPCN`, `SimpleConvolutionalPCN` and `ConvolutionalPCN` still works and raises a `DeprecationWarning`. Without `steps` it now defaults to 1 instead of being required.

- FullPCN (FullPCNetwork and FullPCNetworkT) allocates only the buffers its configured features use (#97). Adam moments exist only for ADAM/ADAMW, the momentum buffer only with momentum, the ePC adjoint only with ePC, and the mu cache only on the input layer. A 784-1000-1000-10 net at batch 500 drops from 85 MB to 48 MB with SGD and to 70 MB with Adam. Training results are bit-identical.
- Breaking, FullPCN only: `set_optimizer("ADAM"/"ADAMW")`, `set_psi_optimizer(...)`, `set_use_momentum(True)` and `set_use_epc(True)` raise `RuntimeError` after `configure()` if the feature was off at `configure()`, because its buffers were never allocated. Pass them to `configure()` instead. Turning a feature off, and switching to SGD, always work.
- Checkpoints from an SGD FullPCN no longer contain Adam moment tensors. An Adam checkpoint still loads into an SGD net (the moments are ignored); an SGD checkpoint cannot resume an Adam net.
- `FullPCNetworkT` no longer reserves arena space for Adam state it keeps in host vectors, which was dead weight.

- `FullPCLayer` uses the fused `FusedActivationDerivativeMultiplyFromPreact` kernel in place of a derivative pass followed by a multiply pass (4 sites). Results are bit-identical for tanh, sigmoid, ReLU and GELU across plain, iPC, momentum and residual runs.

- The first settling step no longer recomputes `mu` that `ProjectForward()` just computed. `ProjectForward()` marks each layer's `mu` as fresh and the first `CalculateState()` reuses it. This covers FullPCNetwork(T), ConvPCNetwork(T), SimpleConvPCNetwork(T) and DiscriminativePCNetwork (so SequentialPCN). Results are bit-identical on 460 recorded arrays. Weight updates, state updates, feedback updates, clamping and resets clear the mark. DirectKPPCNetwork is left alone because its feedback update changes `W` between the projection and the first step, so that `mu` is not redundant.

- `ConvolutionalPCN` and `SimpleConvolutionalPCN` now add the output layer `Convolution(0, 1, 1)` themselves when the architecture does not end with one. Before, a network without it built and trained without error but `predict` returned the last layer's input-shaped state. They also raise a `ValueError` at construction when a kernel is larger than its input, and `train_step`, `predict` and their `_with_projection` variants on both conv networks reject a wrongly sized `X` or `Y` instead of silently truncating it. A model file saved from a network that lacked the output layer no longer loads.

- `SimplePCN.train_step` and `SequentialPCN.train_step` now run the C++ training step instead of a Python copy of the settling loop, which brings the denormal guard. Weights and `predict` outputs are bit-identical to before. The returned energy is now the last settling step's energy (`SimplePCN`) or the energy after the update (`SequentialPCN`), not a sum over all steps. `train_step` with `steps < 1` raises. `DiscriminativePCNetwork::TrainStep` now also updates precision, as `SequentialPCN` always did through Python.

- Weight distribution strings (`dist=` on `configure()` and `randomize_weights()`, `distribution` on the C++ networks) are now validated. Only `"normal"`, `"normal(mean,std)"` and `"uniform(min,max)"` are accepted; anything else, including a bare `"uniform"` or a typo, raises `ValueError` (`std::invalid_argument` in C++). It used to fall back silently to the default normal initialization.

- `FullPCN.predict()` (and `FullPCNetwork` / `FullPCNetworkT::Predict()`) now skips its settling loop unless bPC is on. The forward projection leaves every error at exactly zero, so the loop never changed the output (checked bit for bit across plain, momentum, ePC, cross-entropy, residual and muPC); `inference_steps` now has no effect in those modes and prediction costs one forward pass. `DKPPCN.predict()` and `GaussSeidelPCN.predict()` do the same. With `use_cross_entropy`, `DKPPCN.predict()` now returns the logits; it used to drift toward probabilities as `inference_steps` grew. Every `predict_with_projection()` and the templated and convolutional networks that project forward in `Predict` do the same. Plain `predict()` on `SimplePCN`, `SequentialPCN`, `ConvolutionalPCN` and `SimpleConvolutionalPCN` is unchanged: it starts from zero, so the settling loop computes the answer.

- `deepity.load` and `deepity.resume` skip the initial weight randomization that the load overwrites, about halving the load time of a large model. A file without the training-only tensors still randomizes them.

- `ModelIO::Save()` now writes a validated, aligned safetensors file atomically (temp file plus rename) with a BLAKE3 content hash (`deepity.content_blake3`), `deepity.format_version` and `deepity.kind` metadata, and tensor names `layers.{i}.weight|bias|psi`. `ModelIO::Load()` verifies the file (header limits, offsets, dtypes, hash) before reading, throws `SafeTensorsError` on a corrupt file, and still reads 0.1.0a8 and earlier files (`layer_{i}.W|b|Psi`).

- `ModelIO::Save/Load` (and the network `Save/Load` wrappers) now report failure by exception with the reason instead of returning `false`; they return `true` on success. `FullConvPCNetwork::Save/Load` and `DiscriminativePCNetwork::Save/Load` are no longer `noexcept`, because a corrupt file would otherwise terminate the process.

- `ModelIO::Save()` now throws instead of writing an empty file when a network exposes no weights (for example a GPU Simple network). Before, it silently produced a model with no tensors.

- 4-bit weight types (`fp4_e2m1`, `posit4_0/1/2`) now save packed, two codes per byte, as a 1-D `U8` tensor plus a `deepity.dtypes` entry, so those model files are about half the size and still open in stock safetensors readers. Files from 0.1.0a8 that stored them one byte per element still load. Model files are little endian on every host; big-endian hosts byte-swap on read and write.

### Deprecated

-

### Removed

- Experimental libxsmm (`DEEPITY_USE_LIBXSMM`) and Halide (`DEEPITY_USE_HALIDE`) GEMM paths. Both were off by default and measured slower than oneDNN.
- GGUF reading and writing, URL/`s3://`/`hf://` model sources with a download cache, PyTorch `.pt` import (`import_weights`) and unrolled ONNX settling. The model format is safetensors plus plain forward ONNX export; `load_weights(rename=...)` still loads foreign safetensors files.
- The generated `docs/python` Doxygen output (now git-ignored), stale examples and experiments, unused benchmark images and profiler dumps.

### Fixed

- Changing the learning rate (SGD), inference rate, precision rate, lambda or optimizer after the first step on a CUDA device was ignored by every network that records CUDA graphs, since those values are baked into the recorded kernels. Every network now has `invalidate_captured_graphs()`, and every rate and optimizer setter calls it, so the next step records again. `fit(decay_rate=...)` on a GPU was affected.
- `FullPCN.train_step(..., inference_steps=0)` trained the lower layers on the previous batch's hidden errors, because `BeginBatch()` no longer zeroed them. With no settling steps it now does a full reset.
- A rejected late `set_use_epc(True)` left the network's ePC flag on, so training afterwards wrote through an unallocated buffer. The flag is now set only after every layer accepts it.
- `SimplePCNetworkT` with cross-entropy overwrote the clamped target with logits during training and never gave `Predict()` the logits readout. The readout moved into `Predict()`. All networks now share one `ReadOutLogits()` helper in `utils/LayerError.h` instead of ten copies.
- `deepity.load()` refuses a `GaussSeidelPCN` file saved before the network got its terminal layer, instead of loading it and predicting through an untrained matrix. Retrain and save again. New files carry a `terminal_layer` marker.
- `deepity.load()` no longer fails on a model file whose saved `dist` is not `"normal"`, `"normal(a,b)"` or `"uniform(a,b)"` (for example a bare `"uniform"`, which used to mean normal). It warns and uses `"normal"`. The `randomize_weights` docstrings list the accepted forms.
- A `FullPCN.configure()` re-run that is rejected part-way (for example `optimizer="ADAM"` on an SGD build) now restores every setting it had already changed.
- `DiscriminativePCNetwork::TrainStep` had three copies of the settle sequence. It now uses one `trainPass` lambda like the others.

- CUDA errors are no longer swallowed (#102). The backend records the first CUDA error from any kernel launch, copy, memset, graph launch or sync, and `Synchronize()`, `CopyToHost()`, `CopyCounterToHost()` and `CopyCounterFromHost()` now throw it as `std::runtime_error` (a `RuntimeError` in Python), so an out-of-memory or illegal address no longer gives silently wrong results. A failed CUDA-graph capture clears any error recorded inside it, since the existing fallback to eager launches handles that case. Those four functions, `Tensor::CopyToHost` and `ResyncLogPrecision()` lost `noexcept`. Verified on an A100 with `tests/tCUDAErrorPropagationVerify.cpp`. Errors in `noexcept` functions (`Sum()`, the fused ops) are recorded and surface at the next sync or copy.

- `SimplePCNetwork::TrainStepWithProjection` on a GPU skipped `ProjectForward()` when CUDA graph capture failed and it fell back to plain execution, so that call trained from zero beliefs while the captured and CPU paths projected. Found while merging the three copies of the settle sequence into one (#95). The same merge now covers `FullPCNetwork(T)` and the Simple, Conv, SimpleConv, Discriminative, GaussSeidel, DKP and FullConv networks; behavior is otherwise unchanged.

- Random weight initialization no longer depends on the OpenMP thread count. The CPU backend drew one random stream per thread, so the same `seed` gave different weights on a 4-core laptop and a 48-core node. The buffer is now filled in fixed 4096-element chunks, each seeded from the seed and its chunk index. `tests/pyThreadCountSeedVerify.py` checks 1, 2, 3 and 7 threads. A given seed now produces different numbers than in earlier versions, so seeded results from before this change can't be reproduced.

- `GaussSeidelPCN` had no terminal layer, so its last Linear's output width never existed: `predict` returned the previous layer's prediction (a hidden-width array) and `train_step` clamped `Y` into a buffer of the wrong width. It now adds the terminal layer like every other dense network, so `predict` returns the last Linear's output. `export_onnx` no longer drops the last layer for it, and `train_step`, `predict` and `train_step_with_projection` reject a wrongly sized `X` or `Y`. Results from earlier `GaussSeidelPCN` runs are not comparable.

- `ModelIO::Load()` and `LoadCheckpoint()` silently skipped a tensor missing from the file, leaving random weights. They now throw, naming the tensor. (A file marked as an inference artifact may still lack Psi, and empty tensors are never written.)

- `ModelIO::Save()` truncated every `Psi` tensor (DKP and FullPC feedback weights) whenever a layer's size differed from the next layer's: the state dict labeled Psi `[nextSize, terminal]` while the buffer is `[size, terminal]`, so rows were dropped and a resumed run loaded partly wrong feedback weights. Affects `DirectKPPCLayer`, `DirectKPPCLayerT`, `FullPCLayer` and `FullPCLayerT` (the last also staged too few Psi rows on the host). Files written by 0.1.0a8 and earlier still load; their missing rows keep the network's current values.
- `ModelIO::Load()` now throws on a tensor shape mismatch instead of reading mismatched bytes.

### Security

-

<!--
When cutting a release:
  1. Rename [Unreleased] to the new version + date, e.g. [0.2.0] - 2026-09-01
  2. Add a fresh, empty [Unreleased] section above it using the template above
  3. Add a link reference at the bottom (see the pattern below)
  4. Bump the version in pyproject.toml to match
-->

## [0.1.0a8] - 2026-11-12

### Added

- Weight centering. It makes sure an activation is applied last, which clamps layers predictably. This adds some performance overhead, but may be worth it for constrained problems.

## [0.1.0a7] - 2026-11-09

### Added

- CUDA backend packaged into the published wheels: `pip install pydeepity[cuda]` pulls the matching CUDA 12.6 runtime/cuBLAS libraries, dlopen'd on demand (see `CUDAPluginLoader`). Plain `pip install pydeepity` remains CPU-only and unaffected.

### Fixed

- `tests/*.cpp` benchmark/verification executables didn't receive the same `-march`/ISA compile flags as the `Deepity`/`pydeepity` targets, so Deepity's header-only activation kernels silently compiled against the compiler's default ISA (SSE2) instead of whatever `build.py` selected -- `ActivationBenchmark`/`GflopsBenchmark` were measuring the wrong kernel. `Deepity`/`pydeepity` themselves were unaffected.
- `examples/mnist_cuda.py`'s `TERMINAL_FEED_WEIGHT_DECAY` stabilizer (see `examples/mnist.py` for the full derivation) was never retuned for cuBLAS's GEMM reduction order -- `2e-4` let the terminal-feed weight matrix diverge mid-training (energy spikes, accuracy crashing to the 30-40% range) before partially recovering. Swept and validated over a 100-epoch OSC A100 run; `5e-4` holds a clean >99% plateau with no late crash. Now the default, overridable via a new 4th CLI arg.
- cibuildwheel's `CIBW_ENVIRONMENT_LINUX` (set in CI) was silently overriding, not merging with, `pyproject.toml`'s `[tool.cibuildwheel.linux]` environment table, so the Linux wheel build's CUDA toolchain discovery never saw `CUDACXX`/`CUDAToolkit_ROOT`. Those variables now live directly in `ci.yml`.
- MSVC-only flags (`/openmp:llvm`, `/arch:AVX2`) were leaking onto nvcc's command line during CUDA-language compilation and being misparsed as stray input files; they're no longer applied to `.cu` files on Windows.
- CUTLASS was pinned down to `v3.7.0` (from `v4.8.0`) to sidestep a current, unfixed upstream MSVC incompatibility in its Blackwell (SM100/SM103) kernel headers (`constexpr` functions returning `dim3`, a non-literal type) -- this project only targets `compute_70`-`compute_90` and has no use for those kernels.

<!--
## [0.1.0] - YYYY-MM-DD

### Added

- Initial tracked release.
-->

[Unreleased]: https://github.com/Deepity-HQ/Deepity/compare/v0.1.0b1...HEAD
[0.1.0b1]: https://github.com/Deepity-HQ/Deepity/compare/v0.1.0a9...v0.1.0b1
[0.1.0a9]: https://github.com/Deepity-HQ/Deepity/compare/v0.1.0a8...v0.1.0a9
[0.1.0a8]: https://github.com/Deepity-HQ/Deepity/compare/v0.1.0a7...v0.1.0a8
[0.1.0a7]: https://github.com/Deepity-HQ/Deepity/compare/v0.1.0a6...v0.1.0a7

## Versioning

Deepity follows [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`)
once tagged releases begin:

- **MAJOR**: incompatible C++ or Python API changes (e.g. changing
  `AddLayer`'s signature, renaming/removing a public header or `deepity`
  function).
- **MINOR**: backwards-compatible functionality (new layer types, new
  optimizers, new Python bindings, new build targets).
- **PATCH**: backwards-compatible bug fixes, performance improvements that
  don't change behavior, and documentation-only changes.

Until the first `1.0.0` release, the project may make breaking changes in
`0.x` releases as the API stabilizes; these will still be called out under
**Changed**/**Removed** in this file.

The authoritative version number lives in [`pyproject.toml`](pyproject.toml)
and should be bumped as part of the same PR/commit that promotes
`[Unreleased]` to a versioned entry in this file.
