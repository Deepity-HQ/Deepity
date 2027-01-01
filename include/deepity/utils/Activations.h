#pragma once

/**
 * @file Activations.h
 * @brief Defines the activation functions of a predictive coding model.
 *
 * This is an umbrella header: the actual implementations live in
 * deepity/utils/activations/ (ActivationDispatch.h for the ActivationType
 * dispatch tables, then one header per activation family: Relu.h, Gelu.h,
 * Tanh.h, Sigmoid.h, Linear.h, HardTanh.h, VectorMath.h).
 *
 * @code{.cpp}
 * #include <deepity/utils/Activations.h>
 *
 * Deep::tanh(array, arraysize)
 * @endcode
 *
 * @note Separate implementations exist for AVX512F, AVX2, SSE, and naive.
 *       Memory does NOT need to be aligned.
 * @version 1.1
 * @date 2026-08-23
 * @author Jack Rose
 */

#include <deepity/utils/activations/ActivationDispatch.h>
#include <deepity/utils/activations/Gelu.h>
#include <deepity/utils/activations/HardTanh.h>
#include <deepity/utils/activations/Linear.h>
#include <deepity/utils/activations/Relu.h>
#include <deepity/utils/activations/Sigmoid.h>
#include <deepity/utils/activations/Tanh.h>
#include <deepity/utils/activations/VectorMath.h>
#include <sleef.h>

namespace Deep
{



/// @brief Generic (non-SIMD) counterpart to ActivationScalar(), over
/// any floating-point T, using std::tanh/std::exp instead of Sleef's
/// float-only intrinsics, so this is correct for T=double. Used by
/// CPUBackendT<T, AccumT>'s non-float elementwise fallback path.
template <typename T>
static inline T ActivationScalarT(ActivationType type, T z) noexcept
{
  switch (type)
  {
  case ActivationType::RELU:
    return z > T(0) ? z : T(0);
  case ActivationType::GELU:
  {
    constexpr T c1 = T(0.7978845608028654), c2 = T(0.044715);
    T zsq = z * z;
    T inner = c1 * z + (c2 * c1) * zsq * z;
    T t = std::tanh(inner);
    return T(0.5) * z * (T(1) + t);
  }
  case ActivationType::SIGMOID:
    return T(1) / (T(1) + std::exp(-z));
  case ActivationType::eSIGMOID:
    return T(0.5) + T(0.5) * (z / (T(1) + std::fabs(z)));
  case ActivationType::TANH:
    return std::tanh(z);
  case ActivationType::HARD_TANH:
    return std::clamp(z, T(-1), T(1));
  case ActivationType::LINEAR:
  case ActivationType::NONE:
  default:
    return z;
  }
}

/// @brief Generic (non-SIMD) counterpart to ActivationDerivativeScalar().
template <typename T>
static inline T ActivationDerivativeScalarT(ActivationType dType, T z) noexcept
{
  switch (dType)
  {
  case ActivationType::dRELU:
    return (z > T(0)) ? T(1) : T(0);
  case ActivationType::dGELU:
  {
    constexpr T c1 = T(0.7978845608028654), c2 = T(0.044715);
    T zsq = z * z;
    T inner = c1 * z + (c2 * c1) * zsq * z;
    T t = std::tanh(inner);
    T gprime = c1 + (T(3) * c2 * c1) * zsq;
    return T(0.5) * (T(1) + t) + T(0.5) * z * gprime * (T(1) - t * t);
  }
  case ActivationType::dSIGMOID:
  {
    T sig = T(1) / (T(1) + std::exp(-z));
    return sig * (T(1) - sig);
  }
  case ActivationType::d_eSIGMOID:
  {
    T a = T(1) + std::fabs(z);
    return T(0.5) / (a * a);
  }
  case ActivationType::dTANH:
  {
    T t = std::tanh(z);
    return T(1) - t * t;
  }
  case ActivationType::dHARD_TANH:
    return (z > T(-1) && z < T(1)) ? T(1) : T(0);
  case ActivationType::dLINEAR:
  case ActivationType::NONE:
  default:
    return T(1);
  }
}
} // namespace Deep
