#pragma once
#if defined(__SSE3__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#define DEEPITY_HAS_MXCSR 1
#endif

/**
 * @file DenormalGuard.h
 * @brief Flush-to-zero control that never outlives a library call.
 */

namespace Deep
{
#ifdef DEEPITY_HAS_MXCSR
/// @brief Flushes denormal floats to zero on the calling thread for its lifetime and then restores
/// the previous setting, so a library call never changes how the caller's own math behaves.
class DenormalGuard
{
public:
  DenormalGuard() noexcept : saved(_mm_getcsr())
  {
    _mm_setcsr(saved | (_MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON));
  }
  ~DenormalGuard()
  {
    _mm_setcsr(saved);
  }
  DenormalGuard(const DenormalGuard&) = delete;
  DenormalGuard& operator=(const DenormalGuard&) = delete;

private:
  unsigned saved;
};

/// @brief Turns on flush-to-zero for every OpenMP worker thread and leaves the calling thread's
/// own setting as it was. The caller gets it per call from DenormalGuard instead.
inline void FlushDenormalsOnWorkers() noexcept
{
  const unsigned saved = _mm_getcsr();
#pragma omp parallel
  {
    _mm_setcsr(_mm_getcsr() | (_MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON));
  }
  _mm_setcsr(saved);
}
#else
/// @brief No-op on targets without MXCSR.
class DenormalGuard
{
public:
  DenormalGuard() noexcept = default;
  DenormalGuard(const DenormalGuard&) = delete;
  DenormalGuard& operator=(const DenormalGuard&) = delete;
};

inline void FlushDenormalsOnWorkers() noexcept {}
#endif
} // namespace Deep
