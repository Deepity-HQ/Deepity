#pragma once
#include <deepity/backend/IComputeBackend.h>
#include <deepity/backend/Tensor.h>
#include <deepity/utils/activations/ActivationMacros.h> // RESTRICT
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace Deep
{

/// @brief Templated CPU implementation of IComputeBackendT<T, AccumT>,
///
/// For T=float, GEMM/activation/elementwise methods dispatch through
/// BLAS and the Highway kernels. For other T (double,
/// quantized formats), the same methods fall back to a plain scalar
/// loop.
///
/// Every "Try*" fused-path method (TryFusedMatMul, TryFusedConv*, ...)
/// always returns false: no fused CPU implementation is available
/// through this backend, so callers must use the corresponding
/// unfused sequence. FusedStateUpdate(), FusedStateUpdateMomentum(),
/// FusedActivationDerivativeMultiply(), and
/// FusedActivationDerivativeMultiplyFromPreact() are not implemented
/// and throw if called; see each method's own exception message.
template <typename T, typename AccumT = T>
class CPUBackendT : public IComputeBackendT<T, AccumT>
{
public:
  CPUBackendT() = default;
  ~CPUBackendT() override = default;

  void BeginGraphCapture(size_t slot = 0) noexcept override
  {
    (void)slot;
  }
  bool EndGraphCapture(size_t slot = 0) noexcept override
  {
    (void)slot;
    return true;
  }
  void ReplayGraph(size_t slot = 0) noexcept override
  {
    (void)slot;
  }
  void Synchronize() override {}
  void PrepareForBatchSize(size_t) noexcept override {}
  void SetAllowTF32(bool) noexcept override {}

  T* Allocate(size_t numElements) override;
  void Free(T* ptr) noexcept override;
  void Zero(T* ptr, size_t numElements) noexcept override;
  void Copy(T* dst, const T* src, size_t numElements) noexcept override;
  void CopyFromHost(T* deviceDst, const T* hostSrc, size_t numElements) noexcept override;
  void CopyToHost(T* hostDst, const T* deviceSrc, size_t numElements) override;
  void RandomizeNormal(T* buf, size_t n, AccumT mean, AccumT stddev, uint32_t seed) noexcept override;
  void RandomizeUniform(T* buf, size_t n, AccumT min, AccumT max, uint32_t seed) noexcept override;

  void MatMul(bool transA, bool transB, int M, int N, int K, AccumT alpha, const T* A, int lda,
              const T* B, int ldb, AccumT beta, T* C, int ldc) noexcept override;
  bool SupportsPackedB() const noexcept override;
  size_t PackedBFloats(int M, int N, int K) const noexcept override;
  void PackB(bool transB, int M, int N, int K, const T* B, int ldb, T* packed) noexcept override;
  void MatMulPackedB(bool transA, int M, int N, int K, const T* A, int lda, const T* packed, int ldb,
                     AccumT beta, T* C, int ldc) noexcept override;

  void SumRows(T* dst, const T* src, size_t batchSize, size_t width) noexcept override;
  void CenterRows(T* buf, size_t rows, size_t cols) noexcept override;
  void SumRowsAccum(AccumT* dst, const T* src, size_t batchSize, size_t width) noexcept override;

  void Scale(T* buf, size_t n, AccumT alpha) noexcept override;
  void AxpyInto(T* y, const T* x, size_t n, AccumT alpha) noexcept override;
  void AddBiasBroadcast(T* buf, const T* bias, size_t batchSize, size_t width) noexcept override;
  bool SupportsBiasActivation(ActivationType) const noexcept override
  {
    return true;
  }
  void AddBiasActivation(ActivationType type, T* buf, const T* bias, size_t batchSize,
                         size_t width) noexcept override
  {
    AddBiasBroadcast(buf, bias, batchSize, width);
    this->Activation(type, buf, batchSize * width);
  }


  void Activation(ActivationType type, T* buf, size_t n) noexcept override;
  void ActivationInto(ActivationType type, T* dst, const T* src, size_t n) noexcept override;
  void ActivationDerivativeInto(ActivationType type, T* dst, const T* src, size_t n) noexcept override;
  void ActivationDerivativeIntoAccum(ActivationType type, AccumT* dst, const T* src,
                                     size_t n) noexcept override;
  bool SupportsAdamStepOuterProduct() const noexcept override;
  void AdamStepOuterProduct(T* param, const T* x, const T* y, size_t rows, size_t cols,
                            AccumT scale, AccumT* m, AccumT* v, const int* t, const AccumT* lr,
                            AccumT weightDecay) noexcept override;
  bool SupportsActivationDerivativeFromActivated(ActivationType dType) const noexcept override;
  void TryMultiplyActivationDerivativeFromActivated(ActivationType dType, AccumT* dst, const T* a,
                                                    const T* activated,
                                                    size_t n) noexcept override;


  void ComputeError(T* RESTRICT e, const T* RESTRICT z, const T* RESTRICT mu,
                     size_t n) noexcept override;


  void ComputeSoftmaxCrossEntropyError(T* e, const T* z, const T* mu, size_t batchSize,
                                       size_t nextSize) noexcept override;

  void Im2Col(const T* input, int batchSize, int channels, int height, int width, int kernelH,
             int kernelW, int strideH, int strideW, int padH, int padW,
             T* columns) noexcept override;
  void Col2Im(const T* columns, int batchSize, int channels, int height, int width, int kernelH,
             int kernelW, int strideH, int strideW, int padH, int padW,
             T* outputImage) noexcept override;
  void MaxPool2DForward(const T* input, int batchSize, int channels, int height, int width,
                        int poolH, int poolW, int strideH, int strideW, T* output,
                        int* argmax) noexcept override;
  void MaxPool2DBackward(const T* outputGrad, const int* argmax, int batchSize, int channels,
                         int height, int width, int outH, int outW,
                         T* inputGrad) noexcept override;
  void RepackForBatchedGemm(T* dst, const T* src, size_t batchSize, size_t rows,
                           size_t cols) noexcept override;

  bool TryFusedConvForward(const T*, const T*, T*, AccumT, int, int, int, int, int, int, int, int,
                           int, int, int) noexcept override
  {
    return false;
  }
  bool TryFusedConvBackwardData(const T*, const T*, T*, AccumT, int, int, int, int, int, int, int,
                                int, int, int, int) noexcept override
  {
    return false;
  }
  bool TryFusedConvBackwardFilter(const T*, const T*, T*, AccumT, AccumT, int, int, int, int, int,
                                  int, int, int, int, int, int) noexcept override
  {
    return false;
  }
  void PrepareConvWorkspace(int, int, int, int, int, int, int, int, int, int, int) noexcept override
  {
  }

  void IncrementCounter(int* counter) noexcept override;
  void AdamStep(T* param, const AccumT* grad, AccumT* m, AccumT* v, size_t n, const int* t,
               const AccumT* lr, AccumT beta1 = AccumT(0.9), AccumT beta2 = AccumT(0.999),
               AccumT eps = AccumT(1e-8)) noexcept override;
  void AdamWStep(T* param, const AccumT* grad, AccumT* m, AccumT* v, size_t n, const int* t,
                const AccumT* lr, AccumT weightDecay, AccumT beta1 = AccumT(0.9),
                AccumT beta2 = AccumT(0.999), AccumT eps = AccumT(1e-8)) noexcept override;


  void MultiplyInto(T* dst, const T* a, const T* b, size_t n) noexcept override;
  void MultiplyIntoAccum(AccumT* dst, const T* a, const AccumT* b, size_t n) noexcept override;

  void Fill(T* buf, size_t n, AccumT value) noexcept override;
  void AddBiasPerChannel(T* buf, const T* bias, size_t channels,
                        size_t spatialSize) noexcept override;
  void AddBiasPerChannelNCHW(T* buf, const T* bias, size_t batchSize, size_t channels,
                             size_t spatialSize) noexcept override;

  void AxpyBroadcastInto(T* y, const T* x, const T* factor, size_t batchSize, size_t width,
                        AccumT alpha) noexcept override;
  void UpdatePrecisionFromError(T* p, T* log_p, const T* e, size_t batchSize, size_t width,
                                AccumT pr) noexcept override;
};

} // namespace Deep
