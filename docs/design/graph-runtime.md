# Design: a graph-and-rules runtime for Deepity

Status: implemented. Written 2026-12-23 as a proposal; the runtime it describes now exists (see `docs/graph-model.md`). The hard-coded classes it names (`FullPCN`, `DKPPCN`, `SimplePCN` and the rest) have since been removed, so read them as history.

## 1. Why this document exists

Deepity today has one hard-coded class per predictive-coding variant (`FullPCN`, `DKPPCN`, `SimplePCN`, and so on), roughly 15,800 lines of layer code. Every new learning idea touches the layer, the network, the bindings and the Python wrapper. In the last two weeks that cost was visible:

- `feedback_through_optimizer` was validated in an hour in PyTorch, then took a full change across four C++ files, the bindings, the wrapper and a test in Deepity.
- `psi_rule="dfp"` needed a new chain update in the layer, a network-level scheduler and a new training-step hook.
- A rule that was tried and dropped (orthogonality loss) and one that was built, deleted and may come back (shared top-layer feedback) each cost the same again.

The goal of this proposal is to make a learning rule a *description* that is compiled, not a class that is edited. The engine underneath, the SIMD kernels, the CUDA kernels, the arenas, the model I/O, stays and is reused.

### Goals

1. Express every rule we have shipped or tried this month as a small spec, with no new C++ per rule.
2. Compile a spec into a fixed sequence of kernel calls at setup time, so a train step allocates nothing and has a predictable cost.
3. One model file that can be run as is and trained further.
4. Run on x86 (AVX2, AVX-512), ARM (NEON, SVE) and CUDA from the same spec.
5. Produce a compile-time cost report (flops, bytes moved, bytes of state per step), so claims about speed, memory and energy per token come from the compiler and not from folklore.

### Non-goals

- Not a general autodiff framework. Rules are explicit. A rule says what each parameter's update is. There is no "differentiate this loss".
- Not a replacement for JAX or PyTorch for research prototyping. Prototyping stays there. This runtime is where a rule that has survived goes to run fast and small.
- No new numerical research in this project. It must reproduce current results first.

## 2. What the design has to express

These are the cases the vocabulary must cover. If a concept below can't be written in the spec, the spec is wrong.

| Case | What it needs |
|---|---|
| `FullPCN` default | settling (T steps), local error `z - mu`, optional residual add, local weight update through the optimizer |
| Cross-entropy terminal | terminal error is `softmax(mu) - target`, no settling on the terminal, top-down term skipped when the terminal is unclamped |
| DKP, Kolen-Pollack | a feedback matrix Psi per layer, error from the terminal sent in one hop through Psi times f' of the target layer, Psi trained by `z^T e` |
| `feedback_through_optimizer` | the one-hop direct-feedback error joins the local error, and a single optimizer step at `learning_rate` trains W and b. `feedback_rate` drives Psi only |
| DFP chain | Psi is not trained from activity. Its target is `W_l^T Psi_{l+1}` and it moves toward it at a rate |
| Shared feedback | many layers read one Psi (the top hidden layer's) |
| Orthogonality loss | a periodic extra step on W, every N steps, with its own rate |
| iPC | the weight update happens inside every settling step instead of after the settle |
| ePC | a forward sweep and a backward sweep inside each settling step |
| Streaming / recurrent (new) | a state that persists between samples and feeds the next step |

The last row is new. It is why the design has temporal edges (section 3.3).

## 3. The model: a graph of nodes, edges and phases

### 3.1 Nodes

| Node kind | Holds | Notes |
|---|---|---|
| `state` | a belief `z` of shape `[batch, width]` | one per layer. Can be clamped (input, target) or free |
| `param` | a tensor: W, b, Psi, or any other learned array | has an owner rule and an optimizer state (optional) |
| `const` | a fixed tensor or scalar | masks, scales, rates |
| `scalar` | a runtime-changeable number | learning rate, inference rate, feedback rate, decay. Stored in device memory, never baked (see 5.4) |

A `state` node has an activation (`tanh`, `relu`, `linear`, ...) and optionally `residual: true`. Shapes are static after compile.

### 3.2 Edges

An edge connects nodes and carries a *signal*. Four kinds:

| Edge | Signal | Example |
|---|---|---|
| `predict` | `mu = act(W z + b)` from one state to the next | the forward prediction of a PC layer |
| `error` | `e = z - mu`, or a replacement error (softmax minus target) | local error of a layer |
| `feedback` | the terminal error sent straight to a layer through a feedback `param` | DKP's `Psi e` |
| `temporal` | a state read from the previous sample (`t-1`) | recurrent state, streaming context |

Every edge names its source, target, and the param (if any) it goes through. A `feedback` edge also names the *gate* applied at the target, normally the target layer's own f' (the convention already in the code: the derivative is applied at the source nonlinearity, before the error is projected).

### 3.3 Temporal edges

A `temporal` edge has a delay (1 sample by default) and a rule for what happens at a stream boundary (`reset`, `keep`, or `decay`). The compiler allocates a double buffer for the carried state and swaps it at the end of a sample. Rules:

- A graph without temporal edges must compile to exactly what the fixed classes do today.
- Temporal edges can only point backward in time, so the forward graph stays acyclic within one sample. The compiler checks this.
- Learning *through* time (credit assignment across the delay) is not specified in v1. A temporal edge is read-only for learning. It carries state forward and nothing else. This is a deliberate limit and an open question (section 9).

### 3.4 Phases

One sample is processed in named phases, in order. Rules attach to a phase.

1. `clamp`: write input (and target, in training) into clamped states.
2. `project`: forward pass, set every free state to its prediction (what `ProjectForward` does).
3. `settle` (repeat T times): compute errors, update free states by their error terms.
4. `feedback`: compute direct-feedback errors from the terminal error.
5. `update`: apply every parameter's rule.
6. `housekeeping`: periodic jobs (the orthogonality step every N samples), counters, swap temporal buffers.

`predict` is `clamp` plus `project` only, no learning. The phase list is fixed by the runtime, not user-defined, which keeps the compiled sequence predictable.

## 4. Learning rules built from parts

A rule is attached to a `param` and is built from three kinds of part. All are small, and each maps to a known kernel pattern.

### 4.1 The parts

**Error source.** Where the per-layer error that trains this parameter comes from:

- `local`: the layer's own `z - mu` (times f').
- `feedback(source, via)`: the terminal error sent one hop through the param `via` (times f' of the target layer). `source` is a node, normally the terminal.
- `sum(a, b, ...)`: several error sources added before the update. `feedback_through_optimizer` is `sum(local, feedback(...))`.

**Param target.** For a *feedback* param (Psi), what it learns toward:

- `hebbian(z, e)`: `Psi += rate * z^T e` (Kolen-Pollack).
- `chain(of)`: `Psi = (1-rate) Psi + rate * W^T Psi_above` (DFP).
- `fixed`: never updated (plain DFA).
- `alias(other)`: this param *is* another one (shared feedback). The compiler stores one array.

**Optimizer step.** How a gradient becomes a change: `sgd`, `adam`, `adamw`, each with `lr`, `decay`, plus any extra parts below. The gradient is `error^T z` for a weight and the row sum of the error for a bias.

Two modifiers, usable anywhere:

- `every(N, part)`: run a part only every N samples (orthogonality loss).
- `scale(scalar)`: multiply by a runtime scalar.

**Precision.** A state may carry `precision: {kind, rate, order}`. Its error is scaled by a learned weight before anything reads it, so settling, feedback and the weight update all see the weighted error and none of them changes. The `diagonal` kind keeps one weight per unit, `log p -= rate * mean_batch(0.5 * (p e^2 - 1))` clamped to [-5, 5], and stores `p` and `log p` in the trainable file. `order` is `before_weights` or `after_weights`: whether the precision learns before or after the weights of the same step. A new kind registers a pair of hooks (emit the weighted error, emit the learning step) like any other part. Precision needs the plain settle mode and is not applied to a cross-entropy error or the input.

Three `compat` switches reproduce the C++ precision-weighted network: `stale_update` (the weights learn from the last settling step's error and derivatives, before its belief update), `zero_start` (settling begins from zero hidden beliefs), and the order above. `train_step_with_projection` is `before_weights` with a projected start, and `train_step` is `after_weights` with `zero_start`. The library never updates the terminal state's precision, so a spec that mirrors it leaves the terminal state without one.

**Convolution.** An edge may carry `conv: {in_c, in_h, in_w, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w}`. Its source and destination states are read as channels x height x width, the weight is `[out_c, in_c, k_h, k_w]` and the bias has one value per output channel. Forward, the error carried back to the source, and the weight gradient are three ops that use a backend's fused convolution when it has one (`TryFusedConv*`) and otherwise im2col, one batched product and a repack. Everything else (settling, the optimizers, precision, residual edges, iPC, the file format) is unchanged because the edge still maps a state to a prediction. A convolution edge learns from its local error only: feedback terms, Psi params, periodic jobs, ePC and temporal edges are refused. A state may carry `pool: {k_h, k_w, stride_h, stride_w}`: its prediction is the max-pool of the activated sum of its in-edges, its width is the pooled size, and every edge into it must be a convolution with no residual. The error is carried back through the recorded winners before the activation derivative, so the weight update and the settle step see an ordinary full-size local error.

**Writing a rule in Python.** `dy.register_optimizer`, `register_periodic`, `register_settle` and `register_precision` take a Python function that runs once, while the model compiles, and emits ops through a `dy.Builder` (`b.emit(phase, "axpy", dst=..., a=..., scalar="lr")`, `b.temp`, `b.slot`, `b.emit_gradient`, `b.forward`, and so on). The ops it emits join the same fixed plan as the built-in rules, so a Python rule costs nothing per step and is captured, fused and checked like any other. Buffers are opaque handles, scalars are named by the string a spec gives them, and an optimizer's extra coefficients arrive as `opt["args"]`, a map from a name to a scalar. A spec that names a rule must have it registered before the model is built or loaded. `tests/pyGraphExtensionVerify.py` has a plain SGD and a momentum optimizer written this way.

### 4.2 Rules as written specs

The format is illustrative, not final. It is JSON-like because the model file stores it (section 6).

`FullPCN` with the default direct-feedback behavior:

```
param W[l]:  error = sum(local, feedback(src=terminal, via=Psi[l+1]) at rate=feedback_rate, plain SGD)
param b[l]:  not trained by the feedback term
param Psi[l]: target = hebbian(z[l], e[terminal]), rate = feedback_rate
output W/b:  error = local(terminal), optimizer = configured
```

`feedback_through_optimizer`:

```
param W[l], b[l]:  error = sum(local, feedback(src=terminal, via=Psi[l+1]))
                   optimizer = adamw(lr=learning_rate)        # one step on the summed error
param Psi[l]:      target = hebbian(z[l], e[terminal]), rate = feedback_rate
```

The difference between the two is one line: the feedback term moves from "SGD at the feedback rate" to "inside the summed error".

DFP:

```
param Psi[l]:  target = chain(of=W[l]), rate = feedback_rate     # no activity needed
```

Shared top-layer feedback:

```
param Psi[l] for l below the top hidden layer:  alias(Psi[top])
```

Orthogonality loss:

```
param W[l]:  every(10, orthogonality_step(rate))
```

The point of the table in section 2 is that each of these is a few lines, with no new class.

### 4.3 Validity checks at compile time

- A rule's error source must reach the param's node (a feedback edge must exist, or the source must be local).
- `alias` params need the same shape.
- A `chain` target needs the layer above to have a Psi.
- Combinations known to be wrong are refused with a clear message. Today's examples: `feedback_through_optimizer` with iPC (the pending error would never be consumed), and anything unsupported on the chosen device.

## 5. Compiling to a fixed kernel sequence

### 5.1 Pipeline

1. **Validate.** Shapes, acyclicity (ignoring temporal edges), rule applicability.
2. **Lower** each phase to a straight-line list of *ops*. An op is one call into the existing compute backend interface (`IComputeBackendT`): `MatMul`, `Activation`, `AddBiasBroadcast`, `AdamStep`, fused variants and so on. The op set is small (about 25 primitives, listed in the appendix), a subset of the 77 methods the interface has now.
3. **Plan memory.** Assign every buffer an offset in the arenas (`MemoryArena` on CPU, `DeviceMemoryArena` on GPU) from a liveness analysis. Temporaries with disjoint lifetimes share space. Nothing is allocated after this step.
4. **Fuse.** Match op patterns against the backend's existing `TryFused*` hooks (fused matmul plus bias, fused feedback update, fused activation derivative multiply). If the backend declines, the plain ops run.
5. **Emit.** The result is a flat array of `{op, args, buffers}` records. Running a step is a loop over that array.
6. **Report.** Per phase and per step: flops, bytes read and written, bytes of persistent state, bytes of temporary space. This is the number to cite for memory or energy proxy claims.

### 5.2 Why this is not an interpreter tax

The loop over the op array adds one indirect call per op. A step in the current code is already a sequence of backend calls, and each is a GEMM or a vector pass over thousands of elements. At the measured shape (width 256, batch 1) a step is about 1.4 to 3 ms, so a dispatch cost of tens of nanoseconds per op is well under 1%. This is a claim to be *tested* in phase 1 (section 8), with a hard gate, not assumed.

### 5.3 What "fixed" buys

- No allocation, no branching on configuration in the hot path.
- A deterministic order of operations, which gives reproducible results (the existing model-file work already depends on this).
- Whole-step capture: on CUDA the whole sequence is captured once as a graph (today's `BeginGraphCapture` / `ReplayGraph`), because every buffer address and every kernel is known.
- The compile report.

### 5.4 Scalars are data, not constants

Today a learning rate set on a layer is baked into a captured CUDA graph, so every setter has to invalidate the graph. In this design every rate is a `scalar` node held in device memory and read by the kernel. Changing a rate is a copy of four bytes. Graphs never need re-recording for a rate change. This removes a class of bug (the "changed learning rate takes no effect after capture" gap that the GPU beta tests had to guard against).

## 6. One model file for running and training

### 6.1 Container

Keep safetensors. The library already has a reader and writer with 64-byte alignment, memory-mapped loading, a `deepity.dtypes` metadata entry for 4-bit formats, and Blake3 hashing. The new format uses the same container, so stock safetensors readers still open it.

### 6.2 Contents

The header's metadata gains:

| Key | Content |
|---|---|
| `deepity.format` | integer version of this layout |
| `deepity.graph` | the node and edge list, with shapes and dtypes |
| `deepity.rules` | the rule specs (absent in an inference-only file) |
| `deepity.runtime` | step counter, RNG state, scalar values (rates), stream position |
| `deepity.graph_hash` | Blake3 of the graph and rules, so a checkpoint can check it matches |

Tensors:

- `param/*`: weights, biases and feedback matrices.
- `opt/*`: optimizer moments (Adam `m` and `v`) and their step counts. Present in a trainable file only.
- `state/*`: persistent states (temporal buffers), present only when the model has them.

### 6.3 Two modes

- **Run-only** (`strip`): graph and params. No rules, no optimizer state. Smallest, fastest to load, cannot be trained.
- **Trainable**: everything. Loading it and calling `learn` continues training exactly where it stopped (same moments, same counters, same RNG).

One function strips a trainable file into a run-only one. There is no separate converter.

### 6.4 Compatibility with today

The loader recognizes the present files by their `deepity.*` metadata and the class name, and builds the equivalent graph (`legacy:FullPCN` and so on). Existing models keep loading. Writing is always the new format once the new runtime is the default. This path is also the test oracle for phase 1 (section 8).

## 7. Target devices

| Target | Status today | What the design needs |
|---|---|---|
| x86 AVX2 / AVX-512 | Runtime-dispatched SIMD through Highway, SLEEF for transcendentals, OpenBLAS or MKL for GEMM. CI builds on Ubuntu and Windows | nothing new. The op set maps onto the existing CPU backend |
| ARM NEON / SVE | Not verified. Highway and SLEEF both support AArch64, but I have not seen an ARM build in CI, and `X86Intrinsics.h` exists, so some x86-only code is in the tree | an ARM CI job, an audit of x86-only intrinsics, an ARM GEMM (OpenBLAS or Arm Performance Libraries). Treat as work, not as a given |
| CUDA | Loaded as a plugin, with cuBLAS GEMM, cuDNN convolution, fused kernels, and graph capture in slots | scalars in device memory (5.4), and capturing the whole compiled step |
| Anything else (neuromorphic, microcontrollers) | none | out of scope for v1. The design helps only because the op set is small and the compiled sequence is static. Do not promise more |

Adding a backend means implementing the op set (about 25 primitives) and nothing else. The graph, rules, compiler and file format are device-independent.

## 8. Plan, with gates

Sizes are relative effort: S (days), M (a couple of weeks), L (a month or more).

**Phase 0: a reference interpreter in Python, no C++ (S).** Write the spec vocabulary and a slow interpreter on NumPy. Express the nine cases in section 2 and reproduce today's `FullPCN` results from specs. *Exit gate:* every case in the table is writable, and results match the existing C++ classes (exactly with SGD, within a tolerance with Adam). If a case can't be written, change the vocabulary before any C++.

**Phase 1: compiler and runtime for the fixed classes' behavior (L).** Implement validate, lower, memory plan and emit over the existing CPU backend. Reproduce `FullPCN` default and `feedback_through_optimizer`. *Exit gates:*
- results match the hard-coded classes (the equivalence test I wrote for `feedback_through_optimizer` is the template),
- step time within 5% of the hard-coded class at batch 1 and at the batched sizes in the README,
- zero allocations in a train step (checked by a counting allocator),
- the compile report's flop and byte numbers match a hand count for one network.
*Kill criterion:* if step time is more than 10% worse after tuning, or results cannot be matched, stop. The fixed classes are the fallback and nothing is lost.

**Phase 2: the rest of the rules (M).** DFP chain, shared feedback, orthogonality, iPC, ePC, cross-entropy terminal, residual. Each gets a test against its current class or a PyTorch reference.

**Phase 3: model file (M).** Write and read the new format, strip and trainable modes, legacy loading, checkpoint resume tests (the existing `ModelIO` tests are the oracle).

**Phase 4: CUDA (M).** Scalars in device memory, whole-step capture, the GPU beta tests re-run on an A100.

**Phase 5: ARM (M to L, uncertain).** CI job first. Only then kernels.

**Phase 6: temporal edges and streaming (M).** Specified in 3.3. Gate: a streaming task (the character-level language model) runs with a carried state and matches a PyTorch reference.

The fixed classes stay, unchanged and supported, through phase 3 at least. New features go to the runtime only once phase 1 passes its gates. Until then, new features are built as specs in the Phase 0 interpreter.

## 9. Risks and open questions

1. **Is the project worth doing at all?** The comparison that matters has not been run: the same batched network in Deepity and in compiled JAX, on the same CPU and GPU, plus joules per token at batch 1. If Deepity is not clearly better (say 2x or more) where it matters, the right move may be a JAX library of PC and DKP rules and not a new C++ runtime. That benchmark should run *before* phase 1. This proposal is only worth its cost if the engine has a measured advantage.
2. **Over-generality.** A rule vocabulary rich enough for everything can be slow on everything. The gate in phase 1 is there to catch this. If it fires, shrink the vocabulary, not the gate.
3. **Temporal semantics.** Reading previous state is easy. Learning through it is not defined here, and it is the part a language model would eventually want. v1 does not claim it.
4. **Mixed precision.** The current code has storage type `T` and accumulation type `AccumT`, including 4-bit formats. The graph must carry a dtype per buffer, and the op set must keep the mixed GEMM variants. This is mechanical, but it is a large part of the existing 77-method interface.
5. **Two code paths during migration.** Every fix has to be made twice until the fixed classes are retired. The phase order is chosen to keep that window short, and the equivalence tests keep the two honest.
6. **Maintenance.** One maintainer, a C++ core, SIMD and CUDA. A compiler adds a new subsystem to own. The test oracle (the fixed classes) is what makes that tolerable.
7. **Known bug to carry over or fix.** With one settling step at `inference_rate=0.1`, the output layer's weights grow without bound under Adam (stable at 0.02). The runtime should not copy this silently. Decide in phase 1 whether the spec for the output layer trains from the feedforward activation instead of the settled belief. That is a behavior change and needs sign-off.
8. **Evidence that this fixes the real bottleneck.** The depth gap between DKP and backprop was a feedback-signal problem, not an engineering one (the PyTorch depth test showed it with Adam everywhere). A graph runtime makes it cheaper to *try* feedback ideas. It does not by itself close that gap.

## 10. Decisions needed

1. Run the fair benchmark first (batched DKP in Deepity against compiled JAX, CPU and GPU; joules per token at batch 1 on CPU)? I recommend yes, and before phase 1.
2. Approve phase 0 (the Python reference interpreter and the spec vocabulary) as the next step? It is small, needs no C++, and tests whether the vocabulary covers the nine cases.
3. Confirm the kill criterion for phase 1 (more than 10% slower, or results that can't be matched).
4. Decide whether ARM is a v1 goal or a later one. It needs CI and kernel audit work, and I have not verified that the code builds there.

## Appendix A: the op set (draft)

Mapped to existing `IComputeBackendT` methods.

| Group | Ops |
|---|---|
| GEMM | `matmul`, `matmul_accum` (mixed precision), `matmul_batched`, `matmul_bias` (fused) |
| Elementwise | `activation`, `activation_deriv`, `activation_deriv_mul` (fused), `add`, `axpy`, `scale`, `multiply`, `copy`, `zero` |
| Reductions | `sum_rows` (bias gradient), `softmax`, `softmax_ce_error` |
| Optimizers | `sgd_step` (axpy plus decay), `adam_step`, `adamw_step` |
| Random | `randomize_normal`, `randomize_uniform` (init only) |
| Utility | `center_rows`, `orthogonality_step` (a composite of two matmuls and a subtract), `counter_increment` |
| Capture | `begin_capture`, `end_capture`, `replay` (GPU) |

Convolution (im2col, cuDNN) is a separate group for the conv classes and is not covered in v1.

## Appendix B: a worked compile (one hidden layer, `feedback_through_optimizer`)

Sizes: input 2080, hidden 256, output 65, batch 1. Phases and ops, abbreviated:

```
clamp:     copy(x -> z0), copy(y -> z2)
project:   z1 = act(W0 z0 + b0)               matmul_bias + activation
           mu2 = W1 z1 + b1                   matmul_bias
settle x T: e2 = softmax(mu2) - z2            softmax_ce_error
            e1 = z1 - mu1 ; z1 -= ir * (e1 - (W1^T (e2 * f'(...))))   matmul, activation_deriv_mul, axpy
feedback:  fb = (e2 Psi1^T) * f'(preact1)     matmul, activation_deriv_mul
update:    err0 = e1 * f'(preact1) + fb                       activation_deriv_mul, add
           W0 -= adamw(err0^T z0), b0 -= adam(sum_rows(err0)) adamw_step, adam_step
           err1 = e2                                          (output layer: no feedback term)
           W1 -= adamw(err1^T z1), b1 -= adam(sum_rows(err1)) adamw_step, adam_step
           Psi1 += fl * z1^T e2                               matmul (hebbian target)
```

The compiler would report, for this network, flops and bytes per phase and the persistent bytes (weights, Adam moments, Psi), and would list the three temporary buffers that share space.
