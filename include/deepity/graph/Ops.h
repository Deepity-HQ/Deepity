#pragma once
#include <cstddef>
#include <deepity/utils/ActivationType.h>

namespace Deep::graph
{
enum class OpKind
{
  Zero,
  Copy,
  MatMul,
  AddBias,
  BiasAct,
  Act,
  ActDeriv,
  ActDerivMul,
  Mul,
  Axpy,
  Scale,
  Error,
  ErrorCE,
  SumRows,
  IncCounter,
  Adam,
  AdamW,
  AdamOuter
};

/// @brief One backend call with its buffers bound. A rate is read from `scalar` when the op runs, as
/// c0 + c1 * scalar, so changing a rate never needs a recompile.
struct Op
{
  OpKind kind = OpKind::Zero;
  float* dst = nullptr;
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  float* d = nullptr;
  size_t n = 0;
  int M = 0, N = 0, K = 0;
  bool tA = false, tB = false;
  float beta = 0.0f;
  ActivationType act = ActivationType::LINEAR;
  const float* scalar = nullptr;
  const float* scalarDev = nullptr;
  float c0 = 1.0f, c1 = 0.0f;
  const float* guard = nullptr;
  const float* guard2 = nullptr;
  const float* decay = nullptr;
  int* counter = nullptr;
  bool skipFirst = false;

  float Coef() const noexcept
  {
    return scalar ? c0 + c1 * *scalar : c0;
  }
};
} // namespace Deep::graph
