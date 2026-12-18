/**
 * @file CUDABackendCore.cu
 * @brief CUDABackend lifecycle: construction/destruction, CUDA-graph
 * capture/replay, and raw device memory management (alloc/free/copy/RNG).
 * Mirrors the "Graphs" and "Memory" sections of IComputeBackend.h. Split out
 * of the former monolithic CUDABackend.cu, see CUDABackendGemm.cu,
 * CUDABackendElementwise.cu, CUDABackendActivations.cu,
 * CUDABackendFusedOps.cu, CUDABackendOptimizer.cu, CUDABackendConv.cu for
 * the rest.
 */
#include <cstdint>
#include <cstdlib>
#include <deepity/backend/CUDABackend.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#ifdef DEEPITY_USE_CUDA
#include <curand_kernel.h>

#include "CUDACommon.cuh"

namespace Deep
{
CUDABackend::CUDABackend()
{
  // None of these checked their return code before -- with no GPU
  // actually visible to the process (wrong node, no SLURM GPU
  // allocation, driver/runtime mismatch), every one of them fails and
  // this constructor used to continue anyway with garbage handles,
  // turning a missing-GPU mistake into a segfault with zero diagnostic
  // output the first time something dereferenced one of them, instead
  // of a clear exception right here.
  cudaError_t err = cudaStreamCreate(&this->stream);
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("CUDABackend: cudaStreamCreate failed: ") +
                             cudaGetErrorString(err) +
                             ". Is a GPU actually visible to this process? Check `nvidia-smi` and "
                             "$CUDA_VISIBLE_DEVICES.");

  cublasStatus_t blasErr = cublasCreate(&this->handle);
  if (blasErr != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("CUDABackend: cublasCreate failed (cublasStatus_t=" +
                             std::to_string(static_cast<int>(blasErr)) + ").");
  cublasSetStream(this->handle, this->stream);
#ifdef DEEPITY_USE_CUDNN
  cudnnStatus_t dnnErr = cudnnCreate(&this->cudnnHandle);
  if (dnnErr != CUDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string("CUDABackend: cudnnCreate failed: ") +
                             cudnnGetErrorString(dnnErr));
  cudnnSetStream(this->cudnnHandle, this->stream);
#endif
  // Without this, every GEMM (every conv, since this backend lowers conv
  // to im2col+GEMM) runs in plain FP32 on CUDA cores (~19.5 TFLOPS on an
  // A100) instead of TF32 on tensor cores (~156 TFLOPS) -- the single
  // largest gap between this backend and PyTorch's cuDNN/cuBLAS
  // convolutions, which use TF32 by default. See SetAllowTF32's own doc
  // comment for why a caller doing a finite-difference gradient check
  // needs to turn this back off.
  //
  // DEEPITY_DISABLE_TF32: set this env var to test whether TF32's ~1e-3
  // relative GEMM error is masquerading as signal in a hidden error
  // buffer whose true magnitude is much smaller than that (suspected in
  // the VGG-7 genuine-PC-settling collapse investigation) -- no new
  // binding needed, since this is read once at construction.
  SetAllowTF32(std::getenv("DEEPITY_DISABLE_TF32") == nullptr);

  err = cudaMalloc(&scalarScratch, sizeof(float));
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("CUDABackend: cudaMalloc(scalarScratch) failed: ") +
                             cudaGetErrorString(err));
}

CUDABackend::~CUDABackend()
{
  for (auto& slot : graphSlots)
  {
    if (slot.hasGraph)
    {
      cudaGraphExecDestroy(slot.graphExec);
      cudaGraphDestroy(slot.graph);
    }
  }
  if (onesVector)
    cudaFree(onesVector);
  if (workspace)
    cudaFree(workspace);
  if (scalarScratch)
    cudaFree(scalarScratch);
  if (batchedGemmDeviceA)
    cudaFree(batchedGemmDeviceA);
  if (batchedGemmDeviceB)
    cudaFree(batchedGemmDeviceB);
  if (batchedGemmDeviceC)
    cudaFree(batchedGemmDeviceC);
  if (batchedGemmHostA)
    cudaFreeHost(batchedGemmHostA);
  if (batchedGemmHostB)
    cudaFreeHost(batchedGemmHostB);
  if (batchedGemmHostC)
    cudaFreeHost(batchedGemmHostC);
  if (groupedProblemSizes)
    cudaFree(groupedProblemSizes);
  if (groupedLda)
    cudaFree(groupedLda);
  if (groupedLdb)
    cudaFree(groupedLdb);
  if (groupedLdc)
    cudaFree(groupedLdc);
  if (groupedWorkspace)
    cudaFree(groupedWorkspace);
#ifdef DEEPITY_USE_CUDNN
  cudnnDestroy(this->cudnnHandle);
#endif
  cublasDestroy(this->handle);
  cudaStreamDestroy(this->stream);
}

void CUDABackend::BeginGraphCapture(size_t /*slot*/) noexcept
{
  // Capture itself is a property of the STREAM, not of any particular
  // slot -- the slot only matters once EndGraphCapture() instantiates
  // the result, so it has nothing to do here.
  cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (err != cudaSuccess)
    std::cerr << "cudaStreamBeginCapture failed: " << cudaGetErrorString(err) << "\n";
}

bool CUDABackend::EndGraphCapture(size_t slot) noexcept
{
  cudaGraph_t newGraph;
  cudaError_t err = cudaStreamEndCapture(stream, &newGraph);
  if (err != cudaSuccess)
  {
    std::cerr << "cudaStreamEndCapture failed: " << cudaGetErrorString(err) << "\n";
    cudaerr::Clear();
    return false;
  }

  if (slot >= graphSlots.size())
    graphSlots.resize(slot + 1);
  GraphSlot& s = graphSlots[slot];

  if (s.hasGraph)
  {
    cudaGraphExecDestroy(s.graphExec);
    cudaGraphDestroy(s.graph);
    s.hasGraph = false;
  }

  s.graph = newGraph;
  err = cudaGraphInstantiate(&s.graphExec, s.graph, nullptr, nullptr, 0);
  if (err != cudaSuccess)
  {
    std::cerr << "cudaGraphInstantiate failed: " << cudaGetErrorString(err) << "\n";
    cudaGraphDestroy(s.graph);
    s.graph = nullptr;
    cudaerr::Clear();
    return false;
  }

  s.hasGraph = true;
  return true;
}

void CUDABackend::ReplayGraph(size_t slot) noexcept
{
  if (slot >= graphSlots.size() || !graphSlots[slot].hasGraph)
  {
    std::cerr << "ReplayGraph(slot=" << slot << ") called before any graph was captured "
              << "into that slot.\n";
    return;
  }
  CUDA_RECORD(cudaGraphLaunch(graphSlots[slot].graphExec, stream));
}

void CUDABackend::Synchronize()
{
  CUDA_RECORD(cudaStreamSynchronize(stream));
  cudaerr::ThrowIfSet();
}

std::uintptr_t CUDABackend::GetStreamHandle() const noexcept
{
  return reinterpret_cast<std::uintptr_t>(stream);
}

float* CUDABackend::Allocate(size_t numFloats)
{
  float* ptr = nullptr;
  if (cudaMalloc(&ptr, numFloats * sizeof(float)) != cudaSuccess)
  {
    std::cerr << "Could not allocate memory to CUDA backend.\n";
    return nullptr;
  }
  return ptr;
}

void CUDABackend::Free(float* ptr) noexcept
{
  if (ptr)
    cudaFree(ptr);
}

void CUDABackend::Zero(float* ptr, size_t numFloats) noexcept
{
  if (ptr && numFloats > 0)
    CUDA_RECORD(cudaMemsetAsync(ptr, 0, numFloats * sizeof(float), stream));
}

void CUDABackend::Copy(float* dst, const float* src, size_t numFloats) noexcept
{
  if (dst && src && numFloats > 0)
    CUDA_RECORD(cudaMemcpyAsync(dst, src, numFloats * sizeof(float), cudaMemcpyDefault, stream));
}

void CUDABackend::Copy2D(float* dst, size_t dstStride, const float* src, size_t srcStride,
                         size_t rows, size_t cols) noexcept
{
  if (!dst || !src || rows == 0 || cols == 0)
    return;
  CUDA_RECORD(cudaMemcpy2DAsync(dst, dstStride * sizeof(float), src, srcStride * sizeof(float),
                                cols * sizeof(float), rows, cudaMemcpyDefault, stream));
}

void CUDABackend::CopyFromHost(float* deviceDst, const float* hostSrc, size_t numFloats) noexcept
{
  if (deviceDst && hostSrc && numFloats > 0)
    CUDA_RECORD(cudaMemcpy(deviceDst, hostSrc, numFloats * sizeof(float), cudaMemcpyHostToDevice));
}

void CUDABackend::CopyToHost(float* hostDst, const float* deviceSrc, size_t numFloats)
{
  if (hostDst && deviceSrc && numFloats > 0)
    CUDA_RECORD(cudaMemcpy(hostDst, deviceSrc, numFloats * sizeof(float), cudaMemcpyDeviceToHost));
  cudaerr::ThrowIfSet();
}

void CUDABackend::CopyCounterToHost(int* hostDst, const int* counter)
{
  if (!hostDst || !counter)
    return;
  CUDA_RECORD(cudaStreamSynchronize(stream));
  CUDA_RECORD(cudaMemcpy(hostDst, counter, sizeof(int), cudaMemcpyDeviceToHost));
  cudaerr::ThrowIfSet();
}

void CUDABackend::CopyCounterFromHost(int* counter, const int* hostSrc)
{
  if (!counter || !hostSrc)
    return;
  CUDA_RECORD(cudaStreamSynchronize(stream));
  CUDA_RECORD(cudaMemcpy(counter, hostSrc, sizeof(int), cudaMemcpyHostToDevice));
  cudaerr::ThrowIfSet();
}

__global__ void normal_generation(curandState* state, float* random_numbers, size_t n, float mean,
                                  float stddev, uint32_t seed)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    curand_init(seed, static_cast<unsigned long long>(i), 0, &state[i]);
    random_numbers[i] = mean + stddev * curand_normal(&state[i]);
  }
}

__global__ void uniform_generation(curandState* state, float* random_numbers, size_t n, float min,
                                   float range, uint32_t seed)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    curand_init(seed, static_cast<unsigned long long>(i), 0, &state[i]);
    random_numbers[i] = min + curand_uniform(&state[i]) * range;
  }
}

namespace
{
/// @brief Below this many elements, curand's fixed per-call overhead
/// (cudaMalloc of one curandState per element, a kernel launch, a
/// stream sync) outweighs generating on the host and doing a single
/// cudaMemcpy -- see issue #67. Measured on OSC (A100) with
/// CUDARandomizeBenchmark: host still wins at n=65536 (806 vs 878 us
/// warm mean), gpu wins from n=81920 (1000 vs 886 us). No data point
/// between those, so this is set at the first confirmed gpu win rather
/// than interpolated -- rerun the benchmark if that gap ever matters.
constexpr size_t kGPURandomizeThreshold = 81920;

void HostRandomizeNormal(float* hostBuf, size_t n, float mean, float stddev, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(mean, stddev);
  for (size_t i = 0; i < n; ++i)
    hostBuf[i] = dist(rng);
}

void HostRandomizeUniform(float* hostBuf, size_t n, float min, float max, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(min, max);
  for (size_t i = 0; i < n; ++i)
    hostBuf[i] = dist(rng);
}
} // namespace

void CUDABackend::RandomizeNormalForceHostPath(float* buf, size_t n, float mean, float stddev,
                                               uint32_t seed) noexcept
{
  if (!buf || n == 0)
    return;

  std::vector<float> hostBuf(n);
  HostRandomizeNormal(hostBuf.data(), n, mean, stddev, seed);
  CUDA_RECORD(cudaMemcpy(buf, hostBuf.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

void CUDABackend::RandomizeNormalForceGPUPath(float* buf, size_t n, float mean, float stddev,
                                              uint32_t seed) noexcept
{
  if (!buf || n == 0)
    return;

  curandState* state = nullptr;
  if (CUDA_RECORD(cudaMalloc(&state, n * sizeof(curandState))) != cudaSuccess)
    return;

  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
  normal_generation<<<blocks, BLOCK_SIZE, 0, stream>>>(state, buf, n, mean, stddev, seed);
  CHECK_CUDA_LAUNCH();
  CUDA_RECORD(cudaStreamSynchronize(stream));
  cudaFree(state);
}

void CUDABackend::RandomizeNormal(float* buf, size_t n, float mean, float stddev,
                                  uint32_t seed) noexcept
{
  if (n < kGPURandomizeThreshold)
    RandomizeNormalForceHostPath(buf, n, mean, stddev, seed);
  else
    RandomizeNormalForceGPUPath(buf, n, mean, stddev, seed);
}

void CUDABackend::RandomizeUniformForceHostPath(float* buf, size_t n, float min, float max,
                                                uint32_t seed) noexcept
{
  if (!buf || n == 0)
    return;

  std::vector<float> hostBuf(n);
  HostRandomizeUniform(hostBuf.data(), n, min, max, seed);
  CUDA_RECORD(cudaMemcpy(buf, hostBuf.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

void CUDABackend::RandomizeUniformForceGPUPath(float* buf, size_t n, float min, float max,
                                               uint32_t seed) noexcept
{
  if (!buf || n == 0)
    return;

  curandState* state = nullptr;
  if (CUDA_RECORD(cudaMalloc(&state, n * sizeof(curandState))) != cudaSuccess)
    return;

  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
  uniform_generation<<<blocks, BLOCK_SIZE, 0, stream>>>(state, buf, n, min, max - min, seed);
  CHECK_CUDA_LAUNCH();
  CUDA_RECORD(cudaStreamSynchronize(stream));
  cudaFree(state);
}

void CUDABackend::RandomizeUniform(float* buf, size_t n, float min, float max,
                                   uint32_t seed) noexcept
{
  if (n < kGPURandomizeThreshold)
    RandomizeUniformForceHostPath(buf, n, min, max, seed);
  else
    RandomizeUniformForceGPUPath(buf, n, min, max, seed);
}

__global__ void FillOnesKernel(float* buf, size_t n)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    buf[i] = 1.0f;
}

void CUDABackend::PrepareForBatchSize(size_t batchSize) noexcept
{
  if (onesCapacity < batchSize)
  {
    if (onesVector)
      cudaFree(onesVector);
    CUDA_RECORD(cudaMalloc(&onesVector, batchSize * sizeof(float)));
    onesCapacity = batchSize;
  }
  constexpr int BLOCK_SIZE = 256;
  const int blocks = static_cast<int>((batchSize + BLOCK_SIZE - 1) / BLOCK_SIZE);
  FillOnesKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(onesVector, batchSize);
  CHECK_CUDA_LAUNCH();
}
} // namespace Deep

#endif
