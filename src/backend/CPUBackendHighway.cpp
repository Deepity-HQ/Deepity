/**
 * @file CPUBackendHighway.cpp
 * @brief Google Highway (github.com/google/highway) runtime-dispatched
 * implementations for several CPUBackend elementwise kernels that were
 * previously plain scalar loops: AddBiasPerChannel, Fill, MultiplyInto,
 * and (for a subset of ActivationType, see below)
 * FusedActivationDerivativeMultiply, FusedStateUpdate and
 * FusedStateUpdateMomentum. See CPUBackendHighway.h for why this is its
 * own CMake target, compiled without the project's -march pin.
 *
 * dGELU is never vectorized in FusedActivationDerivativeMultiply,
 * FusedStateUpdate or FusedStateUpdateMomentum: its derivative needs
 * Sleef_tanhf_u10, a transcendental function, and wiring SLEEF's own
 * vectorized tanh into a Highway lane loop was a real, separate piece of
 * work, not rushed into those kernels' own pass. dSIGMOID and dTANH are
 * vectorized in FusedActivationDerivativeMultiply (its "from an already-
 * activated value" closed form needs no transcendental: sig*(1-sig),
 * 1-tanh^2) but NOT in FusedStateUpdate/FusedStateUpdateMomentum (their
 * dType is evaluated from the raw pre-activation z, which for dSIGMOID
 * and dTANH needs std::exp / Sleef_tanhf_u10 respectively -- see
 * ActivationDerivativeScalar in Activations.h). All three transcendental
 * cases stay on CPUBackend.cpp's existing scalar path for whichever of
 * those three kernels needs them.
 *
 * FusedActivationDerivativeMultiplyFromPreact, below, is the exception:
 * it needs the derivative from the raw pre-activation value for EVERY
 * ActivationType (it's SimplePCLayer/SimpleConvPCLayer's correctness-
 * fixed convention, see those layers' own UpdateState()/UpdateWeights()),
 * so skipping dGELU/dSIGMOID/dTANH isn't an option. It uses
 * hwy/contrib/math/math-inl.h's own portable, vectorized Tanh instead of
 * SLEEF -- a few ULP looser (see that header's documented precision
 * tiers), but genuinely SIMD, unlike a scalar std::exp/std::tanh fallback
 * loop (measured: a scalar fallback here was slower overall than the two
 * separate, already-vectorized calls it replaced, because it threw away
 * the 8-16x SIMD width SLEEF already got on the transcendental call --
 * this kernel is what closes that gap properly instead).
 *
 * Deliberately Tanh, not Exp: math-inl.h's Exp is only valid up to
 * float32 +104 (see its own doc comment) with no guardrail past that --
 * dSIGMOID's derivative is written here via the exact identity
 * sigmoid'(z) = 0.25*(1 - tanh(z/2)^2) specifically to route through
 * Tanh's own internal domain-safety clamp instead (it short-circuits to
 * +-1 past |x| > ~18.7, because ITS internal Expm1 call isn't safe past
 * that either). A direct hn::Exp(d, hn::Neg(z)) call silently produced
 * garbage once a layer's pre-activation legitimately drifted past -104
 * during real training, which this file's own kernel verification test
 * (random inputs in [-1.5, 1.5]) had no way to catch -- confirmed by a
 * full MNIST run NaN-ing out around epoch 10 before this fix.
 */
#include <cmath>
#include <cstddef>
#include <limits>

#define HWY_TARGET_INCLUDE "backend/CPUBackendHighway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/math/math-inl.h>

#include "CPUBackendHighway.h"

HWY_BEFORE_NAMESPACE();
namespace Deep
{
namespace HWY_NAMESPACE
{
namespace hn = hwy::HWY_NAMESPACE;

void AddBiasPerChannelHwy(float* buf, const float* bias, size_t channels, size_t spatialSize)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);

  for (size_t c = 0; c < channels; ++c)
  {
    const auto biasVec = hn::Set(d, bias[c]);
    float* row = buf + c * spatialSize;

    size_t s = 0;
    for (; s + lanes <= spatialSize; s += lanes)
    {
      auto v = hn::LoadU(d, row + s);
      hn::StoreU(hn::Add(v, biasVec), d, row + s);
    }
    for (; s < spatialSize; ++s) // scalar tail, never an out-of-bounds read
      row[s] += bias[c];
  }
}

// Mirrors ActivationDerivativeFromActivatedScalar (Activations.h) exactly
// for every case reachable here (dGELU is routed to the scalar path by
// the caller, see CPUBackendHighway.h).
void FusedActivationDerivativeMultiplyHwy(float* dst, const float* a, float* activatedInOut,
                                          ActivationType dType, size_t n)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto one = hn::Set(d, 1.0f);
  const auto two = hn::Set(d, 2.0f);
  const auto zero = hn::Zero(d);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto av = hn::LoadU(d, a + i);
    auto act = hn::LoadU(d, activatedInOut + i);
    decltype(av) deriv;

    switch (dType)
    {
    case ActivationType::dRELU:
      deriv = hn::IfThenElseZero(hn::Gt(act, zero), one);
      break;
    case ActivationType::dSIGMOID:
      deriv = hn::Mul(act, hn::Sub(one, act));
      break;
    case ActivationType::d_eSIGMOID:
      deriv = hn::Mul(two, hn::Mul(act, hn::Sub(one, act)));
      break;
    case ActivationType::dTANH:
      deriv = hn::Sub(one, hn::Mul(act, act));
      break;
    default: // dLINEAR, NONE (dGELU never reaches this function)
      deriv = one;
      break;
    }

    hn::StoreU(hn::Mul(av, deriv), d, dst + i);
    hn::StoreU(deriv, d, activatedInOut + i);
  }

  for (; i < n; ++i) // scalar tail, must match the vector formulas exactly
  {
    float act = activatedInOut[i];
    float deriv;
    switch (dType)
    {
    case ActivationType::dRELU:
      deriv = (act > 0.0f) ? 1.0f : 0.0f;
      break;
    case ActivationType::dSIGMOID:
      deriv = act * (1.0f - act);
      break;
    case ActivationType::d_eSIGMOID:
      deriv = 2.0f * act * (1.0f - act);
      break;
    case ActivationType::dTANH:
      deriv = 1.0f - act * act;
      break;
    default:
      deriv = 1.0f;
      break;
    }
    dst[i] = a[i] * deriv;
    activatedInOut[i] = deriv;
  }
}

void FillHwy(float* buf, size_t n, float value)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto v = hn::Set(d, value);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
    hn::StoreU(v, d, buf + i);
  for (; i < n; ++i) // scalar tail, never an out-of-bounds write
    buf[i] = value;
}

void MultiplyIntoHwy(float* dst, const float* a, const float* b, size_t n)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto va = hn::LoadU(d, a + i);
    auto vb = hn::LoadU(d, b + i);
    hn::StoreU(hn::Mul(va, vb), d, dst + i);
  }
  for (; i < n; ++i) // scalar tail
    dst[i] = a[i] * b[i];
}

// Derivative-from-raw-z formula for the three transcendental-free cases
// this file handles (dRELU, d_eSIGMOID, dLINEAR/NONE); mirrors
// ActivationDerivativeScalar (Activations.h) exactly for those cases.
// dGELU/dSIGMOID/dTANH are never passed in here -- see
// CPUBackendHighway.h's note on the caller-side routing.
// HWY_API (not just "template <...> V Foo(...)"): forces inlining at
// every call site via always_inline. Originally had exactly one
// caller in this file so GCC inlined it anyway at -O3 without being
// asked; adding the f16 kernels below gave each of these three
// helpers 2-3 more call sites, past whatever threshold made GCC's own
// inlining heuristic start leaving a real CALL instruction inside the
// per-lane-group hot loop instead -- measured ~3x slower than the
// scalar fallback it's supposed to beat, confirmed via objdump showing
// the un-inlined `call` between the vcvtph2ps/vcvtps2ph pair.
template <class D, class V> HWY_API V DerivFromRawZHwy(D d, V z, ActivationType dType)
{
  const auto one = hn::Set(d, 1.0f);
  switch (dType)
  {
  case ActivationType::dRELU:
    return hn::IfThenElseZero(hn::Gt(z, hn::Zero(d)), one);
  case ActivationType::d_eSIGMOID:
  {
    auto a = hn::Add(one, hn::Abs(z));
    return hn::Div(hn::Set(d, 0.5f), hn::Mul(a, a));
  }
  default: // dLINEAR, NONE
    return one;
  }
}

void FusedStateUpdateHwy(float* z, const float* feedback, ActivationType dType, const float* e,
                         size_t n, float ir)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto irVec = hn::Set(d, ir);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto zv = hn::LoadU(d, z + i);
    auto deriv = DerivFromRawZHwy(d, zv, dType);
    auto fv = hn::LoadU(d, feedback + i);
    auto ev = hn::LoadU(d, e + i);
    auto update = hn::Sub(hn::Mul(fv, deriv), ev);
    hn::StoreU(hn::MulAdd(irVec, update, zv), d, z + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formulas exactly
  {
    float deriv = (dType == ActivationType::dRELU) ? ((z[i] > 0.0f) ? 1.0f : 0.0f)
                  : (dType == ActivationType::d_eSIGMOID)
                      ? (0.5f / ((1.0f + std::fabs(z[i])) * (1.0f + std::fabs(z[i]))))
                      : 1.0f;
    z[i] += ir * ((feedback[i] * deriv) - e[i]);
  }
}

void FusedStateUpdateMomentumHwy(float* z, float* v, const float* feedback, ActivationType dType,
                                 const float* e, size_t n, float ir, float beta)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto irVec = hn::Set(d, ir);
  const auto betaVec = hn::Set(d, beta);
  const auto oneMinusBetaVec = hn::Set(d, 1.0f - beta);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto zv = hn::LoadU(d, z + i);
    auto deriv = DerivFromRawZHwy(d, zv, dType);
    auto fv = hn::LoadU(d, feedback + i);
    auto ev = hn::LoadU(d, e + i);
    auto update = hn::Sub(hn::Mul(fv, deriv), ev);

    auto vv = hn::LoadU(d, v + i);
    vv = hn::MulAdd(betaVec, vv, hn::Mul(oneMinusBetaVec, update));
    hn::StoreU(vv, d, v + i);
    hn::StoreU(hn::MulAdd(irVec, vv, zv), d, z + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formulas exactly
  {
    float deriv = (dType == ActivationType::dRELU) ? ((z[i] > 0.0f) ? 1.0f : 0.0f)
                  : (dType == ActivationType::d_eSIGMOID)
                      ? (0.5f / ((1.0f + std::fabs(z[i])) * (1.0f + std::fabs(z[i]))))
                      : 1.0f;
    float update = (feedback[i] * deriv) - e[i];
    v[i] = beta * v[i] + (1.0f - beta) * update;
    z[i] += ir * v[i];
  }
}

// Derivative from the pre-activation, mirroring ActivationDerivativeScalar for every type.
// GELU's constants are restated here because Gelu.h pulls in raw AVX intrinsics, which do not
// belong in a file foreach_target.h compiles once per ISA. HWY_API forces inlining.
template <class D, class V> HWY_API V ActivationDerivFromPreactHwy(D d, V z, ActivationType dType)
{
  constexpr float kGeluAlpha = 0.7978845608028654f; // sqrt(2/pi)
  constexpr float kGeluBeta = 0.044715f;
  const auto one = hn::Set(d, 1.0f);

  switch (dType)
  {
  case ActivationType::dRELU:
    return hn::IfThenElseZero(hn::Gt(z, hn::Zero(d)), one);
  case ActivationType::dGELU:
  {
    const auto alpha = hn::Set(d, kGeluAlpha);
    const auto alphaBeta = hn::Set(d, kGeluAlpha * kGeluBeta);
    const auto threeAlphaBeta = hn::Set(d, 3.0f * kGeluAlpha * kGeluBeta);
    const auto half = hn::Set(d, 0.5f);
    auto zsq = hn::Mul(z, z);
    auto inner = hn::MulAdd(alphaBeta, hn::Mul(zsq, z), hn::Mul(alpha, z));
    auto t = hn::Tanh(d, inner);
    auto gprime = hn::MulAdd(threeAlphaBeta, zsq, alpha);
    auto term1 = hn::Mul(half, hn::Add(one, t));
    auto term2 = hn::Mul(half, hn::Mul(z, hn::Mul(gprime, hn::Sub(one, hn::Mul(t, t)))));
    return hn::Add(term1, term2);
  }
  case ActivationType::dSIGMOID:
  {
    // sigmoid'(z) = sigmoid(z)*(1-sigmoid(z)) = 0.25*(1 - tanh(z/2)^2),
    // an exact identity used here INSTEAD of a direct hn::Exp(-z) call
    // specifically to inherit Tanh's own internal domain-safety clamp
    // for huge |z| (see its own impl above: it short-circuits to +-1
    // past abs(x) > ~18.7, precisely because ITS internal Expm1 call
    // isn't safe past that point either -- Exp/Expm1's own documented
    // valid range tops out at +104). A direct hn::Exp(d, hn::Neg(z))
    // call, with no such protection, silently produces garbage once z
    // goes past -104 -- confirmed: this NaN'd a real MNIST training
    // run after ~10 epochs before this fix, once z legitimately
    // drifted past that point.
    auto t = hn::Tanh(d, hn::Mul(z, hn::Set(d, 0.5f)));
    return hn::Mul(hn::Set(d, 0.25f), hn::Sub(one, hn::Mul(t, t)));
  }
  case ActivationType::d_eSIGMOID:
  {
    auto a = hn::Add(one, hn::Abs(z));
    return hn::Div(hn::Set(d, 0.5f), hn::Mul(a, a));
  }
  case ActivationType::dTANH:
  {
    auto t = hn::Tanh(d, z);
    return hn::Sub(one, hn::Mul(t, t));
  }
  case ActivationType::dHARD_TANH:
    return hn::IfThenElseZero(hn::And(hn::Gt(z, hn::Set(d, -1.0f)), hn::Lt(z, one)), one);
  default: // dLINEAR, NONE
    return one;
  }
}

void FusedActivationDerivativeMultiplyFromPreactHwy(float* dst, const float* a, const float* preact,
                                                     ActivationType dType, size_t n)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto zv = hn::LoadU(d, preact + i);
    auto av = hn::LoadU(d, a + i);
    auto deriv = ActivationDerivFromPreactHwy(d, zv, dType);
    hn::StoreU(hn::Mul(av, deriv), d, dst + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formulas exactly
  {
    constexpr float kGeluAlpha = 0.7978845608028654f;
    constexpr float kGeluBeta = 0.044715f;
    float z = preact[i];
    float deriv;
    switch (dType)
    {
    case ActivationType::dRELU:
      deriv = (z > 0.0f) ? 1.0f : 0.0f;
      break;
    case ActivationType::dGELU:
    {
      float zsq = z * z;
      float inner = kGeluAlpha * z + (kGeluBeta * kGeluAlpha) * zsq * z;
      float t = std::tanh(inner);
      float gprime = kGeluAlpha + (3.0f * kGeluBeta * kGeluAlpha) * zsq;
      deriv = 0.5f * (1.0f + t) + 0.5f * z * gprime * (1.0f - t * t);
      break;
    }
    case ActivationType::dSIGMOID:
    {
      // Mirrors the vector path's tanh-based identity exactly, see
      // ActivationDerivFromPreactHwy above.
      float t = std::tanh(0.5f * z);
      deriv = 0.25f * (1.0f - t * t);
      break;
    }
    case ActivationType::d_eSIGMOID:
    {
      float aa = 1.0f + std::fabs(z);
      deriv = 0.5f / (aa * aa);
      break;
    }
    case ActivationType::dTANH:
    {
      float t = std::tanh(z);
      deriv = 1.0f - t * t;
      break;
    }
    case ActivationType::dHARD_TANH:
      deriv = (z > -1.0f && z < 1.0f) ? 1.0f : 0.0f;
      break;
    default:
      deriv = 1.0f;
      break;
    }
    dst[i] = a[i] * deriv;
  }
}

void ComputeSoftmaxCrossEntropyErrorRowHwy(float* eRow, const float* zRow, const float* muRow,
                                            size_t nextSize)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);

  auto vmax = hn::Set(d, -std::numeric_limits<float>::infinity());
  size_t j = 0;
  for (; j + lanes <= nextSize; j += lanes)
    vmax = hn::Max(vmax, hn::LoadU(d, muRow + j));
  float max_val = hn::ReduceMax(d, vmax);
  for (; j < nextSize; ++j) // scalar tail, must match the vector formula exactly
    max_val = std::max(max_val, muRow[j]);

  // See this function's declaration in CPUBackendHighway.h for why
  // hn::Exp is safe here (unlike elsewhere in this file): x <= 0 always.
  auto vsum = hn::Zero(d);
  const auto vmaxb = hn::Set(d, max_val);
  j = 0;
  for (; j + lanes <= nextSize; j += lanes)
  {
    auto vexp = hn::Exp(d, hn::Sub(hn::LoadU(d, muRow + j), vmaxb));
    hn::StoreU(vexp, d, eRow + j); // eRow temporarily holds unnormalized exp
    vsum = hn::Add(vsum, vexp);
  }
  float sum_exp = hn::ReduceSum(d, vsum);
  for (; j < nextSize; ++j)
  {
    float ex = std::exp(muRow[j] - max_val);
    eRow[j] = ex;
    sum_exp += ex;
  }

  const auto vsumb = hn::Set(d, sum_exp);
  j = 0;
  for (; j + lanes <= nextSize; j += lanes)
  {
    auto vprob = hn::Div(hn::LoadU(d, eRow + j), vsumb);
    hn::StoreU(hn::Sub(hn::LoadU(d, zRow + j), vprob), d, eRow + j); // eRow now holds the error
  }
  for (; j < nextSize; ++j)
    eRow[j] = zRow[j] - eRow[j] / sum_exp;
}

// Forward-activation counterpart to ActivationDerivFromPreactHwy above --
// same tanh-identity approach for every transcendental case (GELU,
// SIGMOID, TANH), mirroring Deep::ActivationScalar (Activations.h)
// exactly, for the same reason that function's own doc comment gives.
// See DerivFromRawZHwy's own comment above on why this needs HWY_API
// (forced inlining) now, not just "template <...> V Foo(...)".
template <class D, class V> HWY_API V ActivationForwardHwy(D d, V z, ActivationType type)
{
  switch (type)
  {
  case ActivationType::RELU:
    return hn::Max(z, hn::Zero(d));
  case ActivationType::GELU:
  {
    constexpr float kGeluAlpha = 0.7978845608028654f;
    constexpr float kGeluBeta = 0.044715f;
    auto zsq = hn::Mul(z, z);
    auto inner = hn::MulAdd(hn::Set(d, kGeluBeta * kGeluAlpha), hn::Mul(zsq, z),
                            hn::Mul(hn::Set(d, kGeluAlpha), z));
    auto t = hn::Tanh(d, inner);
    return hn::Mul(hn::Mul(hn::Set(d, 0.5f), z), hn::Add(hn::Set(d, 1.0f), t));
  }
  case ActivationType::SIGMOID:
  {
    auto t = hn::Tanh(d, hn::Mul(z, hn::Set(d, 0.5f)));
    return hn::MulAdd(hn::Set(d, 0.5f), t, hn::Set(d, 0.5f));
  }
  case ActivationType::eSIGMOID:
  {
    auto a = hn::Add(hn::Set(d, 1.0f), hn::Abs(z));
    return hn::MulAdd(hn::Set(d, 0.5f), hn::Div(z, a), hn::Set(d, 0.5f));
  }
  case ActivationType::TANH:
    return hn::Tanh(d, z);
  case ActivationType::HARD_TANH:
    return hn::Max(hn::Set(d, -1.0f), hn::Min(hn::Set(d, 1.0f), z));
  default: // LINEAR, NONE
    return z;
  }
}

void ComputeErrorAndActivationChunkHwy(float* e, float* zF, const float* z, const float* mu,
                                        ActivationType activationType, size_t start, size_t end)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);

  size_t i = start;
  for (; i + lanes <= end; i += lanes)
  {
    auto zv = hn::LoadU(d, z + i);
    hn::StoreU(hn::Sub(zv, hn::LoadU(d, mu + i)), d, e + i);
    hn::StoreU(ActivationForwardHwy(d, zv, activationType), d, zF + i);
  }
  for (; i < end; ++i) // scalar tail -- mirrors Deep::ActivationScalar (Activations.h),
                        // not called directly since that header pulls in SLEEF, which
                        // this isolated, deliberately SLEEF-free target doesn't link
  {
    e[i] = z[i] - mu[i];
    float zi = z[i];
    switch (activationType)
    {
    case ActivationType::RELU:
      zF[i] = zi > 0.0f ? zi : 0.0f;
      break;
    case ActivationType::GELU:
    {
      constexpr float kGeluAlpha = 0.7978845608028654f;
      constexpr float kGeluBeta = 0.044715f;
      float zsq = zi * zi;
      float inner = kGeluAlpha * zi + (kGeluBeta * kGeluAlpha) * zsq * zi;
      zF[i] = 0.5f * zi * (1.0f + std::tanh(inner));
      break;
    }
    case ActivationType::SIGMOID:
      zF[i] = 0.5f + 0.5f * std::tanh(0.5f * zi);
      break;
    case ActivationType::eSIGMOID:
      zF[i] = 0.5f + 0.5f * (zi / (1.0f + std::fabs(zi)));
      break;
    case ActivationType::TANH:
      zF[i] = std::tanh(zi);
      break;
    case ActivationType::HARD_TANH:
      zF[i] = std::max(-1.0f, std::min(1.0f, zi));
      break;
    default: // LINEAR, NONE
      zF[i] = zi;
      break;
    }
  }
}

// Plain-scalar counterparts of ActivationForwardHwy/ActivationDerivFromPreactHwy
// above, used only by the f16 kernels' own scalar tails below (shared
// across all four rather than duplicated per-kernel, since there are
// four call sites here instead of each tail's usual one).
float ActivationForwardScalarF32(ActivationType type, float z)
{
  switch (type)
  {
  case ActivationType::RELU:
    return z > 0.0f ? z : 0.0f;
  case ActivationType::GELU:
  {
    constexpr float kGeluAlpha = 0.7978845608028654f;
    constexpr float kGeluBeta = 0.044715f;
    float zsq = z * z;
    float inner = kGeluAlpha * z + (kGeluBeta * kGeluAlpha) * zsq * z;
    return 0.5f * z * (1.0f + std::tanh(inner));
  }
  case ActivationType::SIGMOID:
    return 0.5f + 0.5f * std::tanh(0.5f * z);
  case ActivationType::eSIGMOID:
    return 0.5f + 0.5f * (z / (1.0f + std::fabs(z)));
  case ActivationType::TANH:
    return std::tanh(z);
  case ActivationType::HARD_TANH:
    return std::max(-1.0f, std::min(1.0f, z));
  default: // LINEAR, NONE
    return z;
  }
}

float ActivationDerivFromPreactScalarF32(ActivationType dType, float z)
{
  constexpr float kGeluAlpha = 0.7978845608028654f;
  constexpr float kGeluBeta = 0.044715f;
  switch (dType)
  {
  case ActivationType::dRELU:
    return z > 0.0f ? 1.0f : 0.0f;
  case ActivationType::dGELU:
  {
    float zsq = z * z;
    float inner = kGeluAlpha * z + (kGeluBeta * kGeluAlpha) * zsq * z;
    float t = std::tanh(inner);
    float gprime = kGeluAlpha + (3.0f * kGeluBeta * kGeluAlpha) * zsq;
    return 0.5f * (1.0f + t) + 0.5f * z * gprime * (1.0f - t * t);
  }
  case ActivationType::dSIGMOID:
  {
    float t = std::tanh(0.5f * z);
    return 0.25f * (1.0f - t * t);
  }
  case ActivationType::d_eSIGMOID:
  {
    float a = 1.0f + std::fabs(z);
    return 0.5f / (a * a);
  }
  case ActivationType::dTANH:
  {
    float t = std::tanh(z);
    return 1.0f - t * t;
  }
  case ActivationType::dHARD_TANH:
    return (z > -1.0f && z < 1.0f) ? 1.0f : 0.0f;
  default: // dLINEAR, NONE
    return 1.0f;
  }
}

// The four kernels below are issue #50's own deliverable: genuine
// Highway lane-level compute for hwy::float16_t, the one quantized
// format meant to get real vectorized arithmetic rather than a
// decode/compute/encode wrapper (see CPUBackendHighway.h's own top
// comment). Each promotes a same-lane-count float16->float group
// (hardware VCVTPH2PS on this machine's f16c-capable AVX2 target),
// reuses ActivationForwardHwy/ActivationDerivFromPreactHwy ABOVE
// bit-for-bit -- the exact same vectorized math already proven
// correct for T=float -- and demotes back (VCVTPS2PH) only where the
// destination is actually f16, not AccumT=float.
// AdamStep/AdamWStep's f16 gap is real (unlike Fill/MultiplyInto/
// AddBiasPerChannel, measured already-fine via GCC auto-vectorizing
// the generic scalar fallback for those -- see the memory note this
// session left on that). grad/m/v are already AccumT=float here, so
// only `param` itself needs the promote/demote wrap.
void AdamStepF16Hwy(hwy::float16_t* param, const float* grad, float* m, float* v, size_t start,
                     size_t end, float stepSize, float beta1, float beta2, float eps)
{
  const hn::ScalableTag<float> d;
  const hn::Rebind<hwy::float16_t, decltype(d)> d16;
  const size_t lanes = hn::Lanes(d);
  const auto vb1 = hn::Set(d, beta1), vb1c = hn::Set(d, 1.0f - beta1);
  const auto vb2 = hn::Set(d, beta2), vb2c = hn::Set(d, 1.0f - beta2);
  const auto vstep = hn::Set(d, stepSize), veps = hn::Set(d, eps);

  size_t i = start;
  for (; i + lanes <= end; i += lanes)
  {
    auto g = hn::LoadU(d, grad + i);
    auto mv = hn::MulAdd(vb1, hn::LoadU(d, m + i), hn::Mul(vb1c, g));
    auto vv = hn::MulAdd(vb2, hn::LoadU(d, v + i), hn::Mul(vb2c, hn::Mul(g, g)));
    hn::StoreU(mv, d, m + i);
    hn::StoreU(vv, d, v + i);
    auto pOld = hn::PromoteTo(d, hn::LoadU(d16, param + i));
    auto p = hn::Sub(pOld, hn::Div(hn::Mul(vstep, mv), hn::Add(hn::Sqrt(vv), veps)));
    hn::StoreU(hn::DemoteTo(d16, p), d16, param + i);
  }
  for (; i < end; ++i) // scalar tail, must match the vector formula exactly
  {
    float g = grad[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * (g * g);
    float p = hwy::ConvertScalarTo<float>(param[i]) - stepSize * m[i] / (std::sqrt(v[i]) + eps);
    param[i] = hwy::ConvertScalarTo<hwy::float16_t>(p);
  }
}

void AdamWStepF16Hwy(hwy::float16_t* param, const float* grad, float* m, float* v, size_t start,
                      size_t end, float stepSize, float beta1, float beta2, float eps,
                      float lrWeightDecay)
{
  const hn::ScalableTag<float> d;
  const hn::Rebind<hwy::float16_t, decltype(d)> d16;
  const size_t lanes = hn::Lanes(d);
  const auto vb1 = hn::Set(d, beta1), vb1c = hn::Set(d, 1.0f - beta1);
  const auto vb2 = hn::Set(d, beta2), vb2c = hn::Set(d, 1.0f - beta2);
  const auto vlrwd = hn::Set(d, lrWeightDecay);
  const auto vstep = hn::Set(d, stepSize), veps = hn::Set(d, eps);

  size_t i = start;
  for (; i + lanes <= end; i += lanes)
  {
    auto g = hn::LoadU(d, grad + i);
    auto mv = hn::MulAdd(vb1, hn::LoadU(d, m + i), hn::Mul(vb1c, g));
    auto vv = hn::MulAdd(vb2, hn::LoadU(d, v + i), hn::Mul(vb2c, hn::Mul(g, g)));
    hn::StoreU(mv, d, m + i);
    hn::StoreU(vv, d, v + i);
    auto p = hn::PromoteTo(d, hn::LoadU(d16, param + i));
    p = hn::Sub(p, hn::Mul(vlrwd, p));
    p = hn::Sub(p, hn::Div(hn::Mul(vstep, mv), hn::Add(hn::Sqrt(vv), veps)));
    hn::StoreU(hn::DemoteTo(d16, p), d16, param + i);
  }
  for (; i < end; ++i) // scalar tail, must match the vector formula exactly
  {
    float g = grad[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * (g * g);
    float p = hwy::ConvertScalarTo<float>(param[i]);
    p -= lrWeightDecay * p;
    p -= stepSize * m[i] / (std::sqrt(v[i]) + eps);
    param[i] = hwy::ConvertScalarTo<hwy::float16_t>(p);
  }
}

void ActivationF16Hwy(ActivationType type, hwy::float16_t* buf, size_t n)
{
  const hn::ScalableTag<float> d32;
  const hn::Rebind<hwy::float16_t, decltype(d32)> d16;
  const size_t lanes = hn::Lanes(d32);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto v32 = hn::PromoteTo(d32, hn::LoadU(d16, buf + i));
    auto r32 = ActivationForwardHwy(d32, v32, type);
    hn::StoreU(hn::DemoteTo(d16, r32), d16, buf + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formula exactly
    buf[i] = hwy::ConvertScalarTo<hwy::float16_t>(
        ActivationForwardScalarF32(type, hwy::ConvertScalarTo<float>(buf[i])));
}

void ActivationIntoF16Hwy(ActivationType type, hwy::float16_t* dst, const hwy::float16_t* src,
                           size_t n)
{
  const hn::ScalableTag<float> d32;
  const hn::Rebind<hwy::float16_t, decltype(d32)> d16;
  const size_t lanes = hn::Lanes(d32);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto v32 = hn::PromoteTo(d32, hn::LoadU(d16, src + i));
    auto r32 = ActivationForwardHwy(d32, v32, type);
    hn::StoreU(hn::DemoteTo(d16, r32), d16, dst + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formula exactly
    dst[i] = hwy::ConvertScalarTo<hwy::float16_t>(
        ActivationForwardScalarF32(type, hwy::ConvertScalarTo<float>(src[i])));
}

void ActivationDerivativeIntoF16Hwy(ActivationType dType, hwy::float16_t* dst,
                                     const hwy::float16_t* src, size_t n)
{
  const hn::ScalableTag<float> d32;
  const hn::Rebind<hwy::float16_t, decltype(d32)> d16;
  const size_t lanes = hn::Lanes(d32);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto zv = hn::PromoteTo(d32, hn::LoadU(d16, src + i));
    auto deriv = ActivationDerivFromPreactHwy(d32, zv, dType);
    hn::StoreU(hn::DemoteTo(d16, deriv), d16, dst + i);
  }
  for (; i < n; ++i) // scalar tail, must match the vector formula exactly
    dst[i] = hwy::ConvertScalarTo<hwy::float16_t>(
        ActivationDerivFromPreactScalarF32(dType, hwy::ConvertScalarTo<float>(src[i])));
}

void ActivationDerivativeIntoAccumF16Hwy(ActivationType dType, float* dst,
                                          const hwy::float16_t* src, size_t n)
{
  const hn::ScalableTag<float> d32;
  const hn::Rebind<hwy::float16_t, decltype(d32)> d16;
  const size_t lanes = hn::Lanes(d32);

  size_t i = 0;
  for (; i + lanes <= n; i += lanes)
  {
    auto zv = hn::PromoteTo(d32, hn::LoadU(d16, src + i));
    auto deriv = ActivationDerivFromPreactHwy(d32, zv, dType);
    hn::StoreU(deriv, d32, dst + i); // dst is AccumT=float, no demote needed
  }
  for (; i < n; ++i) // scalar tail, must match the vector formula exactly
    dst[i] = ActivationDerivFromPreactScalarF32(dType, hwy::ConvertScalarTo<float>(src[i]));
}

void AdamStepChunkHwy(float* param, const float* grad, float* m, float* v, size_t start,
                       size_t end, float stepSize, float beta1, float beta2, float eps)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto vb1 = hn::Set(d, beta1), vb1c = hn::Set(d, 1.0f - beta1);
  const auto vb2 = hn::Set(d, beta2), vb2c = hn::Set(d, 1.0f - beta2);
  const auto vstep = hn::Set(d, stepSize), veps = hn::Set(d, eps);

  size_t i = start;
  for (; i + lanes <= end; i += lanes)
  {
    auto g = hn::LoadU(d, grad + i);
    auto mv = hn::MulAdd(vb1, hn::LoadU(d, m + i), hn::Mul(vb1c, g));
    auto vv = hn::MulAdd(vb2, hn::LoadU(d, v + i), hn::Mul(vb2c, hn::Mul(g, g)));
    hn::StoreU(mv, d, m + i);
    hn::StoreU(vv, d, v + i);
    auto p = hn::Sub(hn::LoadU(d, param + i), hn::Div(hn::Mul(vstep, mv), hn::Add(hn::Sqrt(vv), veps)));
    hn::StoreU(p, d, param + i);
  }
  for (; i < end; ++i) // scalar tail, must match the vector formula exactly
  {
    float g = grad[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * (g * g);
    param[i] -= stepSize * m[i] / (std::sqrt(v[i]) + eps);
  }
}

void AdamWStepChunkHwy(float* param, const float* grad, float* m, float* v, size_t start,
                        size_t end, float stepSize, float beta1, float beta2, float eps,
                        float lrWeightDecay)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto vb1 = hn::Set(d, beta1), vb1c = hn::Set(d, 1.0f - beta1);
  const auto vb2 = hn::Set(d, beta2), vb2c = hn::Set(d, 1.0f - beta2);
  const auto vlrwd = hn::Set(d, lrWeightDecay);
  const auto vstep = hn::Set(d, stepSize), veps = hn::Set(d, eps);

  size_t i = start;
  for (; i + lanes <= end; i += lanes)
  {
    auto g = hn::LoadU(d, grad + i);
    auto mv = hn::MulAdd(vb1, hn::LoadU(d, m + i), hn::Mul(vb1c, g));
    auto vv = hn::MulAdd(vb2, hn::LoadU(d, v + i), hn::Mul(vb2c, hn::Mul(g, g)));
    hn::StoreU(mv, d, m + i);
    hn::StoreU(vv, d, v + i);
    auto p = hn::LoadU(d, param + i);
    p = hn::Sub(p, hn::Mul(vlrwd, p));
    p = hn::Sub(p, hn::Div(hn::Mul(vstep, mv), hn::Add(hn::Sqrt(vv), veps)));
    hn::StoreU(p, d, param + i);
  }
  for (; i < end; ++i) // scalar tail, must match the vector formula exactly
  {
    float g = grad[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * (g * g);
    param[i] -= lrWeightDecay * param[i];
    param[i] -= stepSize * m[i] / (std::sqrt(v[i]) + eps);
  }
}

void AdamWRank1RowsHwy(float* param, const float* x, const float* y, size_t cols, size_t rowStart,
                       size_t rowEnd, float scale, float* m, float* v, float stepSize, float beta1,
                       float beta2, float eps, float lrWeightDecay)
{
  const hn::ScalableTag<float> d;
  const size_t lanes = hn::Lanes(d);
  const auto vb1 = hn::Set(d, beta1), vb1c = hn::Set(d, 1.0f - beta1);
  const auto vb2 = hn::Set(d, beta2), vb2c = hn::Set(d, 1.0f - beta2);
  const auto vlrwd = hn::Set(d, lrWeightDecay);
  const auto vstep = hn::Set(d, stepSize), veps = hn::Set(d, eps);

  for (size_t r = rowStart; r < rowEnd; ++r)
  {
    const float gi = scale * x[r];
    const auto vgi = hn::Set(d, gi);
    float* p_row = param + r * cols;
    float* m_row = m + r * cols;
    float* v_row = v + r * cols;
    size_t j = 0;
    for (; j + lanes <= cols; j += lanes)
    {
      auto g = hn::Mul(vgi, hn::LoadU(d, y + j));
      auto mv = hn::MulAdd(vb1, hn::LoadU(d, m_row + j), hn::Mul(vb1c, g));
      auto vv = hn::MulAdd(vb2, hn::LoadU(d, v_row + j), hn::Mul(vb2c, hn::Mul(g, g)));
      hn::StoreU(mv, d, m_row + j);
      hn::StoreU(vv, d, v_row + j);
      auto p = hn::LoadU(d, p_row + j);
      p = hn::Sub(p, hn::Mul(vlrwd, p));
      p = hn::Sub(p, hn::Div(hn::Mul(vstep, mv), hn::Add(hn::Sqrt(vv), veps)));
      hn::StoreU(p, d, p_row + j);
    }
    for (; j < cols; ++j)
    {
      const float g = gi * y[j];
      m_row[j] = beta1 * m_row[j] + (1.0f - beta1) * g;
      v_row[j] = beta2 * v_row[j] + (1.0f - beta2) * (g * g);
      p_row[j] -= lrWeightDecay * p_row[j];
      p_row[j] -= stepSize * m_row[j] / (std::sqrt(v_row[j]) + eps);
    }
  }
}
} // namespace HWY_NAMESPACE
} // namespace Deep
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace Deep
{
HWY_EXPORT(AddBiasPerChannelHwy);
HWY_EXPORT(FusedActivationDerivativeMultiplyHwy);
HWY_EXPORT(FillHwy);
HWY_EXPORT(MultiplyIntoHwy);
HWY_EXPORT(FusedStateUpdateHwy);
HWY_EXPORT(FusedStateUpdateMomentumHwy);
HWY_EXPORT(FusedActivationDerivativeMultiplyFromPreactHwy);
HWY_EXPORT(ComputeSoftmaxCrossEntropyErrorRowHwy);
HWY_EXPORT(ComputeErrorAndActivationChunkHwy);
HWY_EXPORT(AdamStepChunkHwy);
HWY_EXPORT(AdamWStepChunkHwy);
HWY_EXPORT(AdamWRank1RowsHwy);
HWY_EXPORT(AdamStepF16Hwy);
HWY_EXPORT(AdamWStepF16Hwy);
HWY_EXPORT(ActivationF16Hwy);
HWY_EXPORT(ActivationIntoF16Hwy);
HWY_EXPORT(ActivationDerivativeIntoF16Hwy);
HWY_EXPORT(ActivationDerivativeIntoAccumF16Hwy);

void AddBiasPerChannelDispatch(float* buf, const float* bias, size_t channels,
                               size_t spatialSize) noexcept
{
  HWY_DYNAMIC_DISPATCH(AddBiasPerChannelHwy)(buf, bias, channels, spatialSize);
}

void FusedActivationDerivativeMultiplyDispatch(float* dst, const float* a, float* activatedInOut,
                                               ActivationType dType, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(FusedActivationDerivativeMultiplyHwy)(dst, a, activatedInOut, dType, n);
}

void FillDispatch(float* buf, size_t n, float value) noexcept
{
  HWY_DYNAMIC_DISPATCH(FillHwy)(buf, n, value);
}

void MultiplyIntoDispatch(float* dst, const float* a, const float* b, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(MultiplyIntoHwy)(dst, a, b, n);
}

void FusedStateUpdateDispatch(float* z, const float* feedback, ActivationType dType, const float* e,
                              size_t n, float ir) noexcept
{
  HWY_DYNAMIC_DISPATCH(FusedStateUpdateHwy)(z, feedback, dType, e, n, ir);
}

void FusedStateUpdateMomentumDispatch(float* z, float* v, const float* feedback,
                                      ActivationType dType, const float* e, size_t n, float ir,
                                      float beta) noexcept
{
  HWY_DYNAMIC_DISPATCH(FusedStateUpdateMomentumHwy)(z, v, feedback, dType, e, n, ir, beta);
}

void FusedActivationDerivativeMultiplyFromPreactDispatch(float* dst, const float* a,
                                                          const float* preact, ActivationType dType,
                                                          size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(FusedActivationDerivativeMultiplyFromPreactHwy)(dst, a, preact, dType, n);
}

void ComputeSoftmaxCrossEntropyErrorRowDispatch(float* eRow, const float* zRow,
                                                 const float* muRow, size_t nextSize) noexcept
{
  HWY_DYNAMIC_DISPATCH(ComputeSoftmaxCrossEntropyErrorRowHwy)(eRow, zRow, muRow, nextSize);
}

void ComputeErrorAndActivationChunkDispatch(float* e, float* zF, const float* z, const float* mu,
                                             ActivationType activationType, size_t start,
                                             size_t end) noexcept
{
  HWY_DYNAMIC_DISPATCH(ComputeErrorAndActivationChunkHwy)(e, zF, z, mu, activationType, start, end);
}

void AdamStepChunkDispatch(float* param, const float* grad, float* m, float* v, size_t start,
                           size_t end, float stepSize, float beta1, float beta2,
                           float eps) noexcept
{
  HWY_DYNAMIC_DISPATCH(AdamStepChunkHwy)(param, grad, m, v, start, end, stepSize, beta1, beta2, eps);
}

void AdamWStepChunkDispatch(float* param, const float* grad, float* m, float* v, size_t start,
                            size_t end, float stepSize, float beta1, float beta2, float eps,
                            float lrWeightDecay) noexcept
{
  HWY_DYNAMIC_DISPATCH(AdamWStepChunkHwy)(param, grad, m, v, start, end, stepSize, beta1, beta2, eps,
                                          lrWeightDecay);
}

void AdamWRank1RowsDispatch(float* param, const float* x, const float* y, size_t cols,
                            size_t rowStart, size_t rowEnd, float scale, float* m, float* v,
                            float stepSize, float beta1, float beta2, float eps,
                            float lrWeightDecay) noexcept
{
  HWY_DYNAMIC_DISPATCH(AdamWRank1RowsHwy)(param, x, y, cols, rowStart, rowEnd, scale, m, v,
                                          stepSize, beta1, beta2, eps, lrWeightDecay);
}

void AdamStepF16Dispatch(hwy::float16_t* param, const float* grad, float* m, float* v,
                         size_t start, size_t end, float stepSize, float beta1, float beta2,
                         float eps) noexcept
{
  HWY_DYNAMIC_DISPATCH(AdamStepF16Hwy)(param, grad, m, v, start, end, stepSize, beta1, beta2, eps);
}

void AdamWStepF16Dispatch(hwy::float16_t* param, const float* grad, float* m, float* v,
                          size_t start, size_t end, float stepSize, float beta1, float beta2,
                          float eps, float lrWeightDecay) noexcept
{
  HWY_DYNAMIC_DISPATCH(AdamWStepF16Hwy)(param, grad, m, v, start, end, stepSize, beta1, beta2, eps,
                                       lrWeightDecay);
}

void ActivationF16Dispatch(ActivationType type, hwy::float16_t* buf, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(ActivationF16Hwy)(type, buf, n);
}

void ActivationIntoF16Dispatch(ActivationType type, hwy::float16_t* dst,
                               const hwy::float16_t* src, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(ActivationIntoF16Hwy)(type, dst, src, n);
}

void ActivationDerivativeIntoF16Dispatch(ActivationType dType, hwy::float16_t* dst,
                                         const hwy::float16_t* src, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(ActivationDerivativeIntoF16Hwy)(dType, dst, src, n);
}

void ActivationDerivativeIntoAccumF16Dispatch(ActivationType dType, float* dst,
                                              const hwy::float16_t* src, size_t n) noexcept
{
  HWY_DYNAMIC_DISPATCH(ActivationDerivativeIntoAccumF16Hwy)(dType, dst, src, n);
}
} // namespace Deep
#endif // HWY_ONCE
