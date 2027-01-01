#pragma once
#include <algorithm>
#include <cstddef>
#include <deepity/utils/activations/ActivationMacros.h>

/**
 * @file HardTanh.h
 * @brief hard_tanh and its derivative: clamp(x,-1,1), a piecewise-
 * linear approximation to tanh, bounded above and below unlike ReLU.
 *
 * Scalar only; no SIMD path.
 */

namespace Deep
{
/// @brief hard_tanh(x) = clamp(x, -1, 1).
static inline void hardTanh(float* x, size_t n) noexcept
{
  for (size_t i = 0; i < n; i++)
    x[i] = std::clamp(x[i], -1.0f, 1.0f);
}


/// @brief Two-buffer variant: reads src, writes the derivative into dst.
static inline void dHardTanhInto(float* RESTRICT dst, const float* RESTRICT src, size_t n) noexcept
{
  for (size_t i = 0; i < n; i++)
    dst[i] = (src[i] > -1.0f && src[i] < 1.0f) ? 1.0f : 0.0f;
}
} // namespace Deep
