#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <omp.h>
#include <vector>

#ifdef __linux__
#include <fstream>
#elif defined(_WIN32)
#include <windows.h>
#endif

#ifdef DEEPITY_USE_MKL
#include <mkl_service.h>
#else
extern "C"
{
  /// @brief OpenBLAS's own thread-count setter, declared directly since
  /// OpenBLAS ships no public header for it in this build.
  void openblas_set_num_threads(int num_threads);
  int openblas_get_num_threads(void);
}
#endif

/**
 * @file Optimize.h
 * @brief Defines useful optimization functions of a PC model.
 *
 * This header currently only includes implementation of an L2 Cache size lookup.
 *
 * @code{.cpp}
 * #include <deepity/utils/Optimize.h>
 *
 * size_t sizeofL2 = GetL2CacheBytes();
 * @endcode
 *
 * @note Separate versions exist for Windows VS. Linux.
 * @version 1.0
 * @date 2026-06-21
 * @author Jack Rose
 */
namespace Deep
{
/// @brief Queries the size of this CPU's L2 cache (per-core, level 2),
/// falling back to 512 KiB on platforms where it can't be queried.
inline size_t GetL2CacheBytes()
{
#ifdef __linux__
  std::ifstream f("/sys/devices/system/cpu/cpu0/cache/index2/size");
  size_t kb = 0;
  char unit;
  f >> kb >> unit;
  return kb * 1024;
#elif defined(_WIN32)
  DWORD bufSize = 0;
  GetLogicalProcessorInformation(nullptr, &bufSize);

  const size_t count = static_cast<size_t>(bufSize) / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
  std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buf(count);
  GetLogicalProcessorInformation(buf.data(), &bufSize);

  for (size_t i = 0; i < count; ++i)
  {
    if (buf[i].Relationship == RelationCache && buf[i].Cache.Level == 2)
      return buf[i].Cache.Size;
  }
  return 512 * 1024; // fallback
#else
  return 512 * 1024; // fallback for unknown platforms
#endif
}

/// @brief Picks a batch size (a power of 2 clamped to [64, 512]) sized
/// so a layer's weights plus one batch's activations fit within the
/// L2 cache, for a size -> outSize transition.
/// @param inSize Layer input width.
/// @param outSize Layer output width.
inline size_t AutoBatchSize(size_t inSize, size_t outSize)
{
  size_t l2 = GetL2CacheBytes();

  size_t wSize = inSize * outSize * sizeof(float);
  size_t bytesPerBatch = (outSize + inSize + inSize) * sizeof(float);

  size_t remaining = (l2 > wSize) ? l2 - wSize : l2 / 2;
  size_t B = remaining / bytesPerBatch;

  // Round down to nearest power of 2
  size_t pow2 = 1;
  while (pow2 * 2 <= B)
    pow2 *= 2;

  if (pow2 < 64)
    pow2 = 64;

  if (pow2 > 512)
    pow2 = 512;

  return pow2;
}

/// @brief Best thread count for a batch size: 1 for small batches, scaling up to a cap of 16.
/// DEEPITY_THREADS overrides the count for batches of 32 and up.
static inline int TargetThreads(int batchSize) noexcept
{
  const int THRESHOLD = 32;
  int maxProcs = omp_get_num_procs();

  int scaled =
      (batchSize < 1024) ? 6 : 8 + (batchSize / 1024) * 4; // 6 @ <1024, ~12 @ 2048, ~16 @ 4096
  const int MAX_USEFUL_THREADS = std::min(scaled, 16);

  static const char* sweep = std::getenv("DEEPITY_THREADS");
  if (sweep && batchSize >= THRESHOLD)
    return std::min(maxProcs, std::atoi(sweep));
  return (batchSize < THRESHOLD) ? 1 : std::min(maxProcs, MAX_USEFUL_THREADS);
}

/// @brief OpenMP threads for the loops that run beside the BLAS calls. At a small batch the BLAS call
/// stays on one thread, but the optimizer still streams every weight and is limited by memory
/// bandwidth, which a few threads saturate. DEEPITY_OMP_SMALL overrides the count.
static inline int TargetOmpThreads(int batchSize) noexcept
{
  const int THRESHOLD = 32;
  if (batchSize >= THRESHOLD)
    return TargetThreads(batchSize);
  static const char* env = std::getenv("DEEPITY_OMP_SMALL");
  return std::max(1, std::min(omp_get_num_procs(), env ? std::atoi(env) : 3));
}

/// @brief Sets OpenMP's and the BLAS library's thread count for the given batch size. Compares
/// against the live counts, so it is a cheap no-op when they already match. It changes the whole
/// process: a network calls it at the start of each step so its own batch size wins over whichever
/// network was built last.
/// @param batchSize The batch size about to be processed.
static inline void DynamicThread(int batchSize) noexcept
{
  const int targetThreads = TargetThreads(batchSize);

  const int ompThreads = TargetOmpThreads(batchSize);
  if (omp_get_max_threads() != ompThreads)
    omp_set_num_threads(ompThreads);
#ifdef DEEPITY_USE_MKL
  if (mkl_get_max_threads() != targetThreads)
    mkl_set_num_threads(targetThreads);
#else
  if (openblas_get_num_threads() != targetThreads)
    openblas_set_num_threads(targetThreads);
#endif
}

} // namespace Deep
