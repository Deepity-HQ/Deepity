/**
 * @file CUDABackendGemm.cu
 * @brief CUDABackend's cuBLAS matrix-multiply paths: MatMul and SumRows, plus the TF32 switch.
 * Mirrors the "GEMM" section of IComputeBackend.h.
 */
#include <deepity/backend/CUDABackend.h>

#include "CUDACommon.cuh"

#ifdef DEEPITY_USE_CUDA

namespace Deep
{
void CUDABackend::MatMul(bool transA, bool transB, int M, int N, int K, float alpha, const float* A,
                         int lda, const float* B, int ldb, float beta, float* C, int ldc) noexcept
{
  if (!A || !B || !C)
    return;

  cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

  cublasSgemm(this->handle, opB, opA, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc);
}

void CUDABackend::SetAllowTF32(bool allow) noexcept
{
  this->allowTF32 = allow;
  cublasSetMathMode(this->handle, allow ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
}

void CUDABackend::SumRows(float* dst, const float* src, size_t batchSize, size_t width) noexcept
{
  if (!dst || !src)
    return;

  if (!onesVector || onesCapacity < batchSize)
    PrepareForBatchSize(batchSize);

  float alpha = 1.0f, beta = 0.0f;
  cublasSgemv(
      handle, CUBLAS_OP_N, width, batchSize, &alpha, src, width, onesVector, 1, &beta, dst, 1);
}
} // namespace Deep

#endif
