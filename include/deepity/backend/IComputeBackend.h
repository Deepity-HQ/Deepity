#pragma once
#include <cstddef>
#include <cstdint>
#include <deepity/backend/DeviceType.h>
#include <deepity/utils/Activations.h>

namespace Deep
{

/// @brief Device-agnostic compute backend interface: every numerical
/// primitive a layer/network needs, implemented by CPUBackendT (SIMD/BLAS)
/// and CUDABackend (kernels/cuBLAS).
/// @tparam T Element type for this backend's data buffers (activations,
/// weights, errors, biases, ...).
/// @tparam AccumT Type used for optimizer accumulator state (AdamStep/
/// AdamWStep's grad/m/v/lr) and for scalar hyperparameters/reductions
/// (alpha, beta, eps, ir, Sum()'s return, ...). Defaults to T.
template <typename T, typename AccumT = T>
class IComputeBackendT
{
public:
  virtual ~IComputeBackendT() = default;

  // Graphs

  /// @brief Starts recording subsequent backend calls into a replayable
  /// graph instead of executing them immediately. Pair with
  /// EndGraphCapture().
  /// @param slot Which independent graph slot to (re)capture into. Each
  /// slot keeps its own graph, so independent call sequences (e.g. a
  /// training step vs. a prediction step) can each have their own
  /// without evicting one another.
  virtual void BeginGraphCapture(size_t slot = 0) noexcept = 0;
  /// @brief Ends capture and instantiates the captured graph into @p slot.
  /// @return true if ReplayGraph() is now safe to call for this slot;
  /// false otherwise. Callers must check this -- a failed capture leaves
  /// ReplayGraph() permanently doing nothing on every subsequent call for
  /// that slot.
  virtual bool EndGraphCapture(size_t slot = 0) noexcept = 0;
  /// @brief Launches the graph previously captured and instantiated into
  /// @p slot. No-op if EndGraphCapture() never returned true for that slot.
  /// Asynchronous: returns once the launch is enqueued, not once it
  /// completes. Call Synchronize() afterward if the result must be ready,
  /// e.g. before reading it back on the host.
  virtual void ReplayGraph(size_t slot = 0) noexcept = 0;
  /// @brief Blocks until all previously enqueued work on this backend has
  /// completed. Throws std::runtime_error if the device reported an error since the last
  /// throw (CUDABackend records the first one and raises it here and in the host copies).
  virtual void Synchronize() = 0;

  // Memory

  /// @brief Allocates `numElements` elements of T on this backend's device.
  /// @return nullptr on allocation failure.
  virtual T* Allocate(size_t numElements) = 0;
  /// @brief Frees a buffer previously returned by Allocate(). No-op on nullptr.
  virtual void Free(T* ptr) noexcept = 0;
  /// @brief Zero-fills `numElements` elements of T starting at `ptr`.
  virtual void Zero(T* ptr, size_t numElements) noexcept = 0;
  /// @brief Copies `numElements` elements of T from `src` to `dst`, both on
  /// this backend's own device.
  virtual void Copy(T* dst, const T* src, size_t numElements) noexcept = 0;
  /// @brief Copies `numElements` elements of T from a host buffer into a
  /// device buffer.
  virtual void CopyFromHost(T* deviceDst, const T* hostSrc, size_t numElements) noexcept = 0;
  /// @brief Copies `numElements` elements of T from a device buffer into a
  /// host buffer.
  virtual void CopyToHost(T* hostDst, const T* deviceSrc, size_t numElements) = 0;
  /// @brief Fills `n` elements with samples from a normal distribution.
  /// @param buf Buffer to fill.
  /// @param n Number of elements to fill.
  /// @param mean Distribution mean.
  /// @param stddev Distribution standard deviation.
  /// @param seed RNG seed.
  virtual void RandomizeNormal(T* buf, size_t n, AccumT mean, AccumT stddev,
                               uint32_t seed) noexcept = 0;
  /// @brief Fills `n` elements with samples from a uniform distribution
  /// over [min, max).
  /// @param buf Buffer to fill.
  /// @param n Number of elements to fill.
  /// @param min Distribution lower bound (inclusive).
  /// @param max Distribution upper bound (exclusive).
  /// @param seed RNG seed.
  virtual void RandomizeUniform(T* buf, size_t n, AccumT min, AccumT max,
                                uint32_t seed) noexcept = 0;

  /// @brief Call once, before the first BeginGraphCapture(), for any
  /// backend that needs to prepare batch-size-dependent state.
  virtual void PrepareForBatchSize(size_t batchSize) noexcept = 0;



  // GEMM

  /// @brief C = alpha * op(A) * op(B) + beta * C, the standard BLAS
  /// SGEMM convention (op(X) = X^T if the matching transX is true).
  /// @param transA Whether to transpose A.
  /// @param transB Whether to transpose B.
  /// @param M Rows of op(A) and C.
  /// @param N Columns of op(B) and C.
  /// @param K Columns of op(A), rows of op(B).
  /// @param alpha Scalar multiplied into op(A)*op(B).
  /// @param A Left operand.
  /// @param lda,ldb,ldc Leading dimensions of A, B, C respectively.
  /// @param B Right operand.
  /// @param beta Scalar multiplied into the existing C before accumulating.
  /// @param C Output; also read if beta != 0.
  virtual void MatMul(bool transA, bool transB, int M, int N, int K, AccumT alpha, const T* A,
                      int lda, const T* B, int ldb, AccumT beta, T* C, int ldc) noexcept = 0;

  /// @brief Whether PackB() and MatMulPackedB() exist. A packed B operand is prepared once and then
  /// reused by every MatMulPackedB() call with the same M, N and K, which skips repacking it each time.
  virtual bool SupportsPackedB() const noexcept
  {
    return false;
  }
  /// @brief Floats PackB() writes for an M x N x K product.
  virtual size_t PackedBFloats(int /*M*/, int /*N*/, int /*K*/) const noexcept
  {
    return 0;
  }
  /// @brief Packs op(B) (K x N) for MatMulPackedB(). @p packed must hold PackedBFloats() floats.
  virtual void PackB(bool /*transB*/, int /*M*/, int /*N*/, int /*K*/, const T* /*B*/, int /*ldb*/,
                     T* /*packed*/) noexcept
  {
  }
  /// @brief C = op(A) * packedB + beta * C, with alpha 1. @p ldb is the leading dimension PackB() saw.
  virtual void MatMulPackedB(bool /*transA*/, int /*M*/, int /*N*/, int /*K*/, const T* /*A*/,
                             int /*lda*/, const T* /*packed*/, int /*ldb*/, AccumT /*beta*/,
                             T* /*C*/, int /*ldc*/) noexcept
  {
  }



  /// @brief Whether MatMul() may use TF32 instead of full FP32 on tensor
  /// cores. CUDABackend only; a no-op on the CPU backend. Defaults to allowed.
  /// Turn off before a finite-difference gradient check, where TF32's
  /// reduced precision can mask or fail the check.
  virtual void SetAllowTF32(bool allow) noexcept = 0;


  /// @brief dst[j] = sum over b in [0,batchSize) of src[b*width + j], for
  /// all j in [0,width).
  virtual void SumRows(T* dst, const T* src, size_t batchSize, size_t width) noexcept = 0;


  /// @brief Same operation as SumRows(), but writes into an AccumT* buffer
  /// instead of T*.
  virtual void SumRowsAccum(AccumT* dst, const T* src, size_t batchSize,
                            size_t width) noexcept = 0;


  // Elementwise scalar ops

  /// @brief buf[i] *= alpha for all i in [0, n).
  virtual void Scale(T* buf, size_t n, AccumT alpha) noexcept = 0;
  /// @brief y[i] += alpha * x[i] for all i in [0, n), the standard AXPY.
  virtual void AxpyInto(T* y, const T* x, size_t n, AccumT alpha) noexcept = 0;
  /// @brief buf[row*width + col] += bias[col] for every row in
  /// [0,batchSize) and col in [0,width): broadcasts a per-column bias
  /// across every row.
  virtual void AddBiasBroadcast(T* buf, const T* bias, size_t batchSize,
                                size_t width) noexcept = 0;





  // Activation

  /// @brief Applies `type` to `buf` in place.
  virtual void Activation(ActivationType type, T* buf, size_t n) noexcept = 0;
  /// @brief Two-buffer variant of Activation(): reads src, writes into dst.
  virtual void ActivationInto(ActivationType type, T* dst, const T* src,
                              size_t n) noexcept = 0;
  /// @brief Two-buffer variant of ActivationDerivative(): reads src
  /// (the pre-activation value), writes the derivative into dst.
  virtual void ActivationDerivativeInto(ActivationType type, T* dst, const T* src,
                                        size_t n) noexcept = 0;
  /// @brief Same operation as ActivationDerivativeInto(), but writes
  /// into an AccumT* buffer instead of T*.
  virtual void ActivationDerivativeIntoAccum(ActivationType type, AccumT* dst, const T* src,
                                             size_t n) noexcept = 0;

  /// @brief Whether TryMultiplyActivationDerivativeFromActivated() handles @p dType.
  virtual bool SupportsActivationDerivativeFromActivated(ActivationType dType) const noexcept
  {
    (void)dType;
    return false;
  }
  /// @brief dst[i] = a[i] * f'(x[i]) where only the activated value activated[i] = f(x[i]) is
  /// given, and neither input is overwritten. Only valid where
  /// SupportsActivationDerivativeFromActivated() returned true.
  virtual void TryMultiplyActivationDerivativeFromActivated(ActivationType dType, AccumT* dst,
                                                           const T* a, const T* activated,
                                                           size_t n) noexcept
  {
    (void)dType, (void)dst, (void)a, (void)activated, (void)n;
  }

  /// @brief Whether AddBiasActivation() runs as one fused launch for @p type.
  virtual bool SupportsBiasActivation(ActivationType type) const noexcept
  {
    (void)type;
    return false;
  }
  /// @brief buf[r * width + c] = f(buf[r * width + c] + bias[c]) for every row r. Only valid where
  /// SupportsBiasActivation() returned true.
  virtual void AddBiasActivation(ActivationType type, T* buf, const T* bias, size_t batchSize,
                                 size_t width) noexcept
  {
    (void)type, (void)buf, (void)bias, (void)batchSize, (void)width;
  }

  // Fused PC-specific ops


  /// @brief Same as ComputeErrorAndEnergy(), without computing (or
  /// returning) the energy, for callers that only need e.
  virtual void ComputeError(T* e, const T* z, const T* mu, size_t n) noexcept = 0;



  /// @brief Same as ComputeSoftmaxCrossEntropyErrorAndEnergy(), without
  /// computing (or requiring `rowEnergies` for) the energy, for
  /// callers that only need e.
  virtual void ComputeSoftmaxCrossEntropyError(T* e, const T* z, const T* mu,
                                               size_t batchSize, size_t nextSize) noexcept = 0;


  // Convolution (im2col-based)

  /// @brief Rearranges a whole batch of (channels, height, width) input
  /// images into (channels*kH*kW, outH*outW) column matrices, the
  /// standard im2col transform, in one call. @p input is
  /// [batchSize, channels, height, width] and @p columns is
  /// [batchSize, channels*kH*kW, outH*outW], both contiguous and
  /// batch-major. Positions outside the input (due to padding) are
  /// written as zero. @p columns is fully overwritten, not accumulated
  /// into.
  virtual void Im2Col(const T* input, int batchSize, int channels, int height, int width,
                      int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
                      T* columns) noexcept = 0;

  /// @brief The adjoint of Im2Col(): scatters a whole batch of
  /// (channels*kH*kW, outH*outW) column-gradient buffers back into
  /// (channels, height, width) images, in one call. Accumulates into
  /// @p outputImage (does not zero it first) -- zero the destination
  /// first for a fresh result.
  virtual void Col2Im(const T* columns, int batchSize, int channels, int height, int width,
                      int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
                      T* outputImage) noexcept = 0;

  /// @brief Batched 2D max pooling, no padding. @p input is [batchSize,
  /// channels, height, width], @p output and @p argmax are [batchSize,
  /// channels, outH, outW]. @p argmax records, per output position, the
  /// winning input position's flat (row*width+col) offset within its
  /// channel plane, consumed by MaxPool2DBackward().
  virtual void MaxPool2DForward(const T* input, int batchSize, int channels, int height,
                                int width, int poolH, int poolW, int strideH, int strideW,
                                T* output, int* argmax) noexcept = 0;

  /// @brief The adjoint of MaxPool2DForward(): scatters a batch of
  /// [batchSize, channels, outH, outW] gradients back into [batchSize,
  /// channels, height, width] using the recorded @p argmax. Accumulates
  /// into @p inputGrad (does not zero it first).
  virtual void MaxPool2DBackward(const T* outputGrad, const int* argmax, int batchSize,
                                 int channels, int height, int width, int outH, int outW,
                                 T* inputGrad) noexcept = 0;

  /// @brief Repacks a [batchSize, rows, cols] tensor (batch-major) into
  /// [rows, batchSize, cols] (row-major, batch second), i.e.
  /// dst[row][batch][col] = src[batch][row][col], keeping the innermost
  /// `cols` dimension contiguous on both sides.
  virtual void RepackForBatchedGemm(T* dst, const T* src, size_t batchSize, size_t rows,
                                    size_t cols) noexcept = 0;

  /// @brief Attempts a single fused convolution forward pass: @p output =
  /// @p alpha * conv(@p input, @p W), in NCHW layout.
  /// @return false (without touching @p output) if this backend has no
  /// fused path, letting the caller fall back to the manual
  /// Im2Col()+RepackForBatchedGemm()+MatMul() sequence.
  /// @param W [outChannels, inChannels, kernelH, kernelW].
  /// @note Use AddBiasPerChannelNCHW(), not AddBiasPerChannel(), for the
  /// bias-add on this output layout.
  virtual bool TryFusedConvForward(const T* input, const T* W, T* output, AccumT alpha,
                                   int batchSize, int inChannels, int height, int width,
                                   int outChannels, int kernelH, int kernelW, int strideH,
                                   int strideW, int padH, int padW) noexcept = 0;

  /// @brief The adjoint of TryFusedConvForward() w.r.t. @p input.
  /// Overwrites @p inputGrad = @p alpha * convBackwardData(@p outputGrad,
  /// @p W) -- unlike Col2Im(), this does not accumulate; zero the
  /// destination first if accumulation is needed.
  /// @return false if this backend has no fused path.
  virtual bool TryFusedConvBackwardData(const T* outputGrad, const T* W, T* inputGrad,
                                        AccumT alpha, int batchSize, int inChannels, int height,
                                        int width, int outChannels, int kernelH, int kernelW,
                                        int strideH, int strideW, int padH, int padW) noexcept = 0;

  /// @brief The adjoint of TryFusedConvForward() w.r.t. @p W: @p dW =
  /// @p alpha * convBackwardFilter(@p input, @p outputGrad) + @p beta *
  /// @p dW, matching MatMul()'s own alpha/beta convention.
  /// @return false if this backend has no fused path.
  virtual bool TryFusedConvBackwardFilter(const T* input, const T* outputGrad, T* dW,
                                          AccumT alpha, AccumT beta, int batchSize, int inChannels,
                                          int height, int width, int outChannels, int kernelH,
                                          int kernelW, int strideH, int strideW, int padH,
                                          int padW) noexcept = 0;

  /// @brief Pre-grows this backend's conv workspace (used by
  /// TryFusedConvForward() and friends) to fit this shape. Must be
  /// called for every distinct conv shape before the first
  /// BeginGraphCapture(). No-op on backends with no such workspace.
  virtual void PrepareConvWorkspace(int batchSize, int inChannels, int height, int width,
                                    int outChannels, int kernelH, int kernelW, int strideH,
                                    int strideW, int padH, int padW) noexcept = 0;

  // Optimizer

  /// @brief Atomically increments *counter by 1.
  virtual void IncrementCounter(int* counter) noexcept = 0;

  /// @brief Reads a counter (as used by IncrementCounter()) into host memory. Waits for queued
  /// work first. Host-resident backends just read it.
  virtual void CopyCounterToHost(int* hostDst, const int* counter)
  {
    Synchronize();
    *hostDst = *counter;
  }
  /// @brief Overwrites a counter from host memory; the reverse of CopyCounterToHost().
  virtual void CopyCounterFromHost(int* counter, const int* hostSrc)
  {
    Synchronize();
    *counter = *hostSrc;
  }

  /// @brief Adam update for `n` parameters in place.
  /// @param param Parameters to update, in storage type T.
  /// @param grad Gradient w.r.t. param, in accumulator type AccumT.
  /// @param m Adam's first-moment (momentum) buffer, persistent across calls.
  /// @param v Adam's second-moment (variance) buffer, persistent across calls.
  /// @param n Number of parameters.
  /// @param t Device-resident step count (read, not written here; see
  /// IncrementCounter()).
  /// @param lr Device-resident learning rate.
  /// @param beta1,beta2 Momentum/variance EMA decay rates.
  /// @param eps Denominator stabilizer.
  virtual void AdamStep(T* param, const AccumT* grad, AccumT* m, AccumT* v, size_t n, const int* t,
                        const AccumT* lr, AccumT beta1 = AccumT(0.9), AccumT beta2 = AccumT(0.999),
                        AccumT eps = AccumT(1e-8)) noexcept = 0;
  /// @brief Same as AdamStep(), plus decoupled weight decay (AdamW):
  /// param -= lr * weightDecay * param, applied before the Adam step itself.
  virtual void AdamWStep(T* param, const AccumT* grad, AccumT* m, AccumT* v, size_t n,
                         const int* t, const AccumT* lr, AccumT weightDecay,
                         AccumT beta1 = AccumT(0.9), AccumT beta2 = AccumT(0.999),
                         AccumT eps = AccumT(1e-8)) noexcept = 0;

  /// @brief Whether AdamStepOuterProduct() is available.
  virtual bool SupportsAdamStepOuterProduct() const noexcept
  {
    return false;
  }
  /// @brief AdamW step on a rows x cols matrix whose gradient is scale * x[r] * y[c], the
  /// gradient of one sample, without storing it. weightDecay 0 is plain Adam.
  virtual void AdamStepOuterProduct(T* param, const T* x, const T* y, size_t rows, size_t cols,
                                    AccumT scale, AccumT* m, AccumT* v, const int* t,
                                    const AccumT* lr, AccumT weightDecay) noexcept
  {
    (void)param, (void)x, (void)y, (void)rows, (void)cols, (void)scale, (void)m, (void)v, (void)t,
        (void)lr, (void)weightDecay;
  }



  /// @brief dst[i] = a[i] * b[i] for all i in [0, n), elementwise product.
  virtual void MultiplyInto(T* dst, const T* a, const T* b, size_t n) noexcept = 0;
  /// @brief Same operation as MultiplyInto(), but dst and b are AccumT*
  /// (a stays T*).
  virtual void MultiplyIntoAccum(AccumT* dst, const T* a, const AccumT* b, size_t n) noexcept = 0;
  /// @brief buf[i] = value for all i in [0, n).
  virtual void Fill(T* buf, size_t n, AccumT value) noexcept = 0;
  /// @brief buf[r*cols + c] -= mean_c(buf[r*cols + c]) for every row r
  /// of a dense row-major (rows, cols) matrix, in place. Used to remove
  /// the common-mode drift of a weight matrix's rows. For sub-16-bit T the
  /// subtraction re-rounds to T.
  virtual void CenterRows(T* buf, size_t rows, size_t cols) noexcept = 0;
  /// @brief Convolutional bias-add: buf[c*spatialSize + s] += bias[c] for
  /// all c in [0,channels), s in [0,spatialSize). Per-channel broadcast
  /// across spatial positions. For a shared bias across a batch, fold
  /// batchSize into @p spatialSize; for a per-batch-item bias, call once
  /// per item with @p buf offset to that item's slice.
  virtual void AddBiasPerChannel(T* buf, const T* bias, size_t channels,
                                 size_t spatialSize) noexcept = 0;

  /// @brief Convolutional bias-add for the batch-major NCHW layout:
  /// buf[b*channels*spatialSize + c*spatialSize + s] += bias[c] for all
  /// b in [0,batchSize), c in [0,channels), s in [0,spatialSize). Use
  /// this (not AddBiasPerChannel()) when batch is the outermost
  /// dimension and batchSize > 1.
  virtual void AddBiasPerChannelNCHW(T* buf, const T* bias, size_t batchSize,
                                     size_t channels, size_t spatialSize) noexcept = 0;

  // Precision-weighted PC ops (convolutional and discriminative)


  /// @brief y[b*width+i] += alpha * x[b*width+i] * factor[i], for every b
  /// in [0,batchSize), i in [0,width): AxpyInto with an added
  /// per-position factor broadcast across the batch dimension.
  virtual void AxpyBroadcastInto(T* y, const T* x, const T* factor, size_t batchSize,
                                 size_t width, AccumT alpha) noexcept = 0;


  /// @brief Precision update from accumulated squared error: for each i
  /// in [0,width), grad = mean_{b in [0,batchSize)} of
  /// 0.5*(p[i]*e[b*width+i]^2 - 1); log_p[i] -= pr*grad, clamped to
  /// [-5,5]; p[i] = exp(log_p[i]).
  virtual void UpdatePrecisionFromError(T* p, T* log_p, const T* e, size_t batchSize,
                                        size_t width, AccumT pr) noexcept = 0;
};

/// @brief Non-templated alias: `IComputeBackend` is `IComputeBackendT<float,
/// float>`.
using IComputeBackend = IComputeBackendT<float, float>;

} // namespace Deep
