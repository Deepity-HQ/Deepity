/**
 * @file CUDABackendFusedOps.cu
 * @brief CUDABackend's fused PC-specific ops: the settling-step state
 * update (plain and momentum variants), Gaussian error/energy, and softmax
 * cross-entropy error/energy. Mirrors the "Fused PC-specific ops" section of
 * IComputeBackend.h (minus TryFusedForwardPass, see CUDABackendGemm.cu).
 * Split out of the former monolithic CUDABackend.cu, see
 * CUDABackendCore.cu, CUDABackendGemm.cu, CUDABackendElementwise.cu,
 * CUDABackendActivations.cu, CUDABackendOptimizer.cu, CUDABackendConv.cu for
 * the rest.
 */
#include <cmath>
#include <deepity/backend/CUDABackend.h>
#include <iostream>

#ifdef DEEPITY_USE_CUDA
#include "CUDACommon.cuh"

namespace Deep
{


__global__ void ComputeErrorKernel(float* e, const float* z, const float* mu, size_t n)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    e[i] = z[i] - mu[i];
}




void CUDABackend::ComputeError(float* e, const float* z, const float* mu, size_t n) noexcept
{
  if (!e || !z || !mu || n == 0)
    return;
  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
  ComputeErrorKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(e, z, mu, n);
  CHECK_CUDA_LAUNCH();
}

// One block per batch row (not one thread): SOFTMAX_BLOCK_SIZE threads
// cooperate across the nextSize class dimension via a classic
// shared-memory halving reduction, so a small batchSize no longer leaves
// almost the entire GPU idle while each of the few threads serially walks
// the whole class dimension four times. SOFTMAX_BLOCK_SIZE must stay a
// power of two (the halving reduction relies on it) and must match the
// launch configuration below exactly.
constexpr int SOFTMAX_BLOCK_SIZE = 256;

__global__ void SoftmaxCrossEntropyKernel(float* e, const float* z, const float* mu,
                                          size_t batchSize, size_t nextSize, float* rowEnergies)
{
  size_t b = blockIdx.x;
  if (b >= batchSize)
    return;

  size_t base = b * nextSize;
  const float eps = 1e-8f;
  int tid = threadIdx.x;

  __shared__ float sdata[SOFTMAX_BLOCK_SIZE];

  // Row max, reduced across the block (numerically-stable softmax).
  float local_max = -INFINITY;
  for (size_t j = tid; j < nextSize; j += SOFTMAX_BLOCK_SIZE)
    local_max = fmaxf(local_max, mu[base + j]);
  sdata[tid] = local_max;
  __syncthreads();
  for (int stride = SOFTMAX_BLOCK_SIZE / 2; stride > 0; stride >>= 1)
  {
    if (tid < stride)
      sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
    __syncthreads();
  }
  float max_val = sdata[0];
  __syncthreads();

  // exp(mu - max) and its row sum, same reduction shape.
  float local_sum = 0.0f;
  for (size_t j = tid; j < nextSize; j += SOFTMAX_BLOCK_SIZE)
  {
    float ex = expf(mu[base + j] - max_val);
    e[base + j] = ex;
    local_sum += ex;
  }
  sdata[tid] = local_sum;
  __syncthreads();
  for (int stride = SOFTMAX_BLOCK_SIZE / 2; stride > 0; stride >>= 1)
  {
    if (tid < stride)
      sdata[tid] += sdata[tid + stride];
    __syncthreads();
  }
  float sum_exp = sdata[0];
  // Every thread still needs to read sum_exp out of sdata[0] before any
  // thread starts overwriting sdata[] below -- without this barrier a
  // fast thread's write could stomp sdata[0] before a slow thread's read.
  __syncthreads();

  // Normalize to a probability (always), optionally reducing the
  // cross-entropy row energy alongside it.
  bool needRowEnergy = (rowEnergies != nullptr);
  float local_energy = 0.0f;
  for (size_t j = tid; j < nextSize; j += SOFTMAX_BLOCK_SIZE)
  {
    float prob = e[base + j] / sum_exp;
    e[base + j] = prob;
    if (needRowEnergy)
      local_energy -= z[base + j] * logf(prob + eps);
  }
  if (needRowEnergy)
  {
    sdata[tid] = local_energy;
    __syncthreads();
    for (int stride = SOFTMAX_BLOCK_SIZE / 2; stride > 0; stride >>= 1)
    {
      if (tid < stride)
        sdata[tid] += sdata[tid + stride];
      __syncthreads();
    }
    if (tid == 0)
      rowEnergies[b] = sdata[0];
  }

  for (size_t j = tid; j < nextSize; j += SOFTMAX_BLOCK_SIZE)
    e[base + j] = z[base + j] - e[base + j];
}


void CUDABackend::ComputeSoftmaxCrossEntropyError(float* e, const float* z, const float* mu,
                                                  size_t batchSize, size_t nextSize) noexcept
{
  if (!e || !z || !mu || batchSize == 0 || nextSize == 0)
    return;

  SoftmaxCrossEntropyKernel<<<(int)batchSize, SOFTMAX_BLOCK_SIZE, 0, stream>>>(
      e, z, mu, batchSize, nextSize, /*rowEnergies=*/nullptr);
  CHECK_CUDA_LAUNCH();
}





bool CUDABackend::SupportsActivationDerivativeFromActivated(ActivationType dType) const noexcept
{
  return dType == ActivationType::dTANH || dType == ActivationType::dSIGMOID ||
         dType == ActivationType::dLINEAR || dType == ActivationType::dRELU;
}

__global__ void MultiplyDerivativeFromActivatedKernel(float* dst, const float* a,
                                                      const float* activated, ActivationType dType,
                                                      size_t n)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = a[i] * ActivationDerivativeFromActivatedDevice(dType, activated[i]);
}

void CUDABackend::TryMultiplyActivationDerivativeFromActivated(ActivationType dType, float* dst,
                                                               const float* a,
                                                               const float* activated,
                                                               size_t n) noexcept
{
  if (!dst || !a || !activated || n == 0)
    return;
  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
  MultiplyDerivativeFromActivatedKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(dst, a, activated, dType, n);
  CHECK_CUDA_LAUNCH();
}

bool CUDABackend::SupportsBiasActivation(ActivationType type) const noexcept
{
  return type == ActivationType::TANH || type == ActivationType::SIGMOID ||
         type == ActivationType::RELU || type == ActivationType::LINEAR;
}

// Same formulas as tanhKernelInto, sigmoidKernelInto and ReluKernelInto, so the fused and unfused
// paths agree bit for bit.
__global__ void AddBiasActivationKernel(float* buf, const float* bias, ActivationType type,
                                        size_t total, size_t width)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  float x = buf[i] + bias[i % width];
  float y = x;
  if (type == ActivationType::TANH)
  {
#if __CUDA_ARCH__ >= 800
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
#else
    y = tanhf(x);
#endif
  }
  else if (type == ActivationType::SIGMOID)
  {
    float t;
#if __CUDA_ARCH__ >= 800
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
#else
    t = tanhf(0.5f * x);
#endif
    y = fmaf(0.5f, t, 0.5f);
  }
  else if (type == ActivationType::RELU)
    y = fmaxf(0.0f, x);
  buf[i] = y;
}

void CUDABackend::AddBiasActivation(ActivationType type, float* buf, const float* bias,
                                    size_t batchSize, size_t width) noexcept
{
  const size_t total = batchSize * width;
  if (!buf || !bias || total == 0)
    return;
  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((total + BLOCK_SIZE - 1) / BLOCK_SIZE);
  AddBiasActivationKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(buf, bias, type, total, width);
  CHECK_CUDA_LAUNCH();
}







__global__ void UpdatePrecisionFromErrorKernel(float* p, float* log_p, const float* e,
                                               size_t batchSize, size_t width, float pr)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width)
  {
    float grad = 0.0f;
    for (size_t b = 0; b < batchSize; ++b)
    {
      float err = e[b * width + i];
      grad += 0.5f * (p[i] * err * err - 1.0f);
    }
    grad /= (float)batchSize;

    float newLogP = log_p[i] - pr * grad;
    newLogP = fmaxf(-5.0f, fminf(newLogP, 5.0f));
    log_p[i] = newLogP;
    p[i] = expf(newLogP);
  }
}

void CUDABackend::UpdatePrecisionFromError(float* p, float* log_p, const float* e, size_t batchSize,
                                           size_t width, float pr) noexcept
{
  if (!p || !log_p || !e || batchSize == 0 || width == 0)
    return;
  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((width + BLOCK_SIZE - 1) / BLOCK_SIZE);
  UpdatePrecisionFromErrorKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
      p, log_p, e, batchSize, width, pr);
  CHECK_CUDA_LAUNCH();
}
} // namespace Deep

#endif
