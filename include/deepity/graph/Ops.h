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
  MulBroadcast,
  PrecisionUpdate,
  SumRows,
  IncCounter,
  Adam,
  AdamW,
  AdamOuter,
  ConvForward,
  ConvBackData,
  ConvBackFilter,
  AddBiasChannel,
  ChannelSum,
  MaxPool,
  MaxUnpool,
  CenterRows,
  MatMulPackedB,
  PackB
};

/// @brief One max pooling: a [C, H, W] map pooled to [C, outH, outW].
struct PoolGeom
{
  int C = 0, H = 0, W = 0;
  int kH = 0, kW = 0, strideH = 1, strideW = 1;
  int outH = 0, outW = 0;
};

/// @brief The shape of one convolution. States are flat [batch, channels * height * width].
struct ConvGeom
{
  int inC = 0, inH = 0, inW = 0;
  int outC = 0, outH = 0, outW = 0;
  int kH = 0, kW = 0, strideH = 1, strideW = 1, padH = 0, padW = 0;

  size_t ColRows() const noexcept
  {
    return (size_t)inC * kH * kW;
  }
  size_t ColCols() const noexcept
  {
    return (size_t)outH * outW;
  }
  /// Floats of scratch one conv op needs for a batch: columns, repacked columns and repacked output.
  size_t Scratch(size_t batch) const noexcept
  {
    return batch * (2 * ColRows() * ColCols() + (size_t)outC * ColCols());
  }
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
  ConvGeom conv;
  PoolGeom pool;
  int* index = nullptr;

  float Coef() const noexcept
  {
    return scalar ? c0 + c1 * *scalar : c0;
  }
};
} // namespace Deep::graph
