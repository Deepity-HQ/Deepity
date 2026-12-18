#include <algorithm>
#include <deepity/backend/CPUBackend.h>
#include <deepity/layers/GaussSeidelPCLayer.h>
#include <deepity/utils/LayerBindHelpers.h>
#include <deepity/utils/LayerError.h>
#include <deepity/utils/RandomizeDistribution.h>

namespace Deep
{
namespace
{
void DeleteBackend(IComputeBackend* p)
{
  delete p;
}
void NoOpDeleter(IComputeBackend*) {}
} // namespace

GaussSeidelPCLayer::GaussSeidelPCLayer(int size, int nextSize, int batchSize, float learningRate,
                                       float inferenceRate, float lmbda, ActivationType aType,
                                       ActivationType dType, IComputeBackend* backend)
    : batchSize(batchSize)
    , lr(learningRate)
    , ir(inferenceRate)
    , lmbda(lmbda)
    , activationType(aType)
    , derivativeType(dType)
    , backend(backend ? backend : new CPUBackend(), backend ? NoOpDeleter : DeleteBackend)
{
  this->size = size;
  this->nextSize = nextSize;

  localArena = std::make_unique<MemoryArena>(GetRequiredFloats());
  BindMemory(*localArena);
}

void GaussSeidelPCLayer::SetLearningRate(float learningRate) noexcept
{
  lr = learningRate;
  if (lr_device)
    backend->CopyFromHost(lr_device, &lr, 1);
}

void GaussSeidelPCLayer::ClampState(const std::vector<float>& inputData) noexcept
{
  size_t copyFloats = (std::min)(inputData.size(), (size_t)batchSize * size);
  backend->CopyFromHost(z, inputData.data(), copyFloats);
  isClamped = true;
}

void GaussSeidelPCLayer::UnclampState() noexcept
{
  isClamped = false;
}

void GaussSeidelPCLayer::ResetState() noexcept
{
  size_t ownStateSize = (size_t)batchSize * size;
  backend->Zero(z, ownStateSize);
  backend->Zero(e, ownStateSize);
  backend->Zero(dz_dt, ownStateSize);
  if (nextSize > 0)
  {
    backend->Zero(mu, (size_t)batchSize * nextSize);
    backend->Zero(preact, (size_t)batchSize * nextSize);
  }
  isClamped = false;
}

void GaussSeidelPCLayer::UpdateState() noexcept
{
  size_t ownStateSize = (size_t)batchSize * size;

  if (isClamped)
    return;

  // Feedback goes through E (the independently-initialized,
  // never-updated feedback-alignment matrix), not W. The derivative
  // applies at the source (mu's own nonlinearity), to e_above using
  // the PREVIOUS timestep's preact (held over, not yet fresh for this
  // one -- same staleness as mu/e_above), before projecting through E.
  if (layerAbove != nullptr && nextSize > 0)
  {
    size_t outSize = (size_t)batchSize * nextSize;
    const float* e_above = layerAbove->GetErrors();

    backend->ActivationDerivativeInto(derivativeType, feedbackError, preact, outSize);
    backend->MultiplyInto(feedbackError, e_above, feedbackError, outSize);

    backend->MatMul(
        /*transA=*/false,
        /*transB=*/false,
        batchSize,
        (int)size,
        (int)nextSize,
        1.0f,
        feedbackError,
        (int)nextSize,
        E,
        (int)size,
        0.0f,
        dz_dt,
        (int)size);
  }
  else
  {
    backend->Zero(dz_dt, ownStateSize);
  }

  backend->AxpyInto(dz_dt, e, ownStateSize, -1.0f);
  backend->AxpyInto(z, dz_dt, ownStateSize, ir);
}

void GaussSeidelPCLayer::ComputePrediction() noexcept
{
  if (nextSize == 0)
    return;

  size_t Nout = (size_t)batchSize * nextSize;

  backend->MatMul(
      /*transA=*/false,
      /*transB=*/true,
      batchSize,
      (int)nextSize,
      (int)size,
      1.0f,
      z,
      (int)size,
      W,
      (int)size,
      0.0f,
      mu,
      (int)nextSize);

  backend->AddBiasBroadcast(mu, b, batchSize, nextSize);

  // Snapshotted BEFORE Activation() overwrites mu in place, same
  // reasoning as SimplePCLayer/SimpleConvPCLayer's own preact. mu
  // still ends this function clean and activated, same invariant the
  // class doc already requires.
  backend->Copy(preact, mu, Nout);
  backend->Activation(activationType, mu, Nout);
}

float GaussSeidelPCLayer::ComputeError(bool needEnergy) noexcept
{
  size_t ownStateSize = (size_t)batchSize * size;

  if (layerBelow == nullptr)
  {
    backend->Zero(e, ownStateSize);
    return 0.0f;
  }

  return ComputeLayerError(*backend, useCrossEntropy, needEnergy, e, z, layerBelow->GetMu(), (size_t)batchSize,
                           (size_t)size, rowEnergies);
}

void GaussSeidelPCLayer::UpdateWeights() noexcept
{
  if (layerAbove == nullptr || nextSize == 0)
    return;

  size_t Nout = (size_t)batchSize * nextSize;
  const float* e_above = layerAbove->GetErrors();

  // feedbackError := e_above * f'(preact), using the final preact from
  // this timestep's last ComputePrediction() call.
  backend->ActivationDerivativeInto(derivativeType, feedbackError, preact, Nout);
  backend->MultiplyInto(feedbackError, e_above, feedbackError, Nout);
  const float* local_grad = feedbackError;

  switch (opt)
  {
  case OptimizerType::SGD:
  {
    if (lmbda > 0.0f)
      backend->Scale(W, (size_t)nextSize * size, 1.0f - lmbda);

    float lr_batch = lr / batchSize;

    backend->MatMul(
        /*transA=*/true,
        /*transB=*/false,
        (int)nextSize,
        (int)size,
        batchSize,
        lr_batch,
        local_grad,
        (int)nextSize,
        z,
        (int)size,
        1.0f,
        W,
        (int)size);

    backend->SumRows(biasGradScratch, local_grad, batchSize, nextSize);
    backend->AxpyInto(b, biasGradScratch, nextSize, lr_batch);
    break;
  }
  case OptimizerType::ADAM:
  case OptimizerType::ADAMW:
  {
    backend->IncrementCounter(t_device);

    float grad_scale = -1.0f / batchSize;

    backend->MatMul(
        /*transA=*/true,
        /*transB=*/false,
        (int)nextSize,
        (int)size,
        batchSize,
        grad_scale,
        local_grad,
        (int)nextSize,
        z,
        (int)size,
        0.0f,
        grad_W,
        (int)size);

    backend->SumRows(grad_b, local_grad, batchSize, nextSize);
    backend->Scale(grad_b, nextSize, grad_scale);

    if (opt == OptimizerType::ADAMW)
      backend->AdamWStep(W, grad_W, m_W, v_W, (size_t)nextSize * size, t_device, lr_device, lmbda);
    else
      backend->AdamStep(W, grad_W, m_W, v_W, (size_t)nextSize * size, t_device, lr_device);

    backend->AdamStep(b, grad_b, m_b, v_b, nextSize, t_device, lr_device);
    break;
  }
  }
}

void GaussSeidelPCLayer::RandomizeWeights(std::mt19937& twister, const char* distribution) noexcept
{
  if (nextSize == 0)
    return;

  size_t Wsz = (size_t)size * nextSize;
  float limit = std::sqrt(2.0f / (size + nextSize));

  std::uniform_int_distribution<uint32_t> seedDist;
  uint32_t seedW = seedDist(twister);
  RandomizeWithDistribution(backend.get(), W, Wsz, distribution, seedW, 0.0f, limit);

  // E: feedback-alignment matrix, an independent random draw with
  // its own seed, uniform +-0.3, not the Gaussian/Xavier-style
  // limit W uses above. Never touched again after this.
  uint32_t seedE = seedDist(twister);
  backend->RandomizeUniform(E, Wsz, -0.3f, 0.3f, seedE);
}

size_t GaussSeidelPCLayer::GetRequiredFloats() const noexcept
{
  auto pad16 = [](size_t n) { return (n + 15) & ~(size_t)15; };

  size_t total = 0;
  size_t own_state_size = (size_t)batchSize * size;

  total += pad16(own_state_size) * 2; // z, e
  total += pad16(own_state_size);     // dz_dt
  if (nextSize == 0)
    total += pad16(batchSize); // rowEnergies

  if (nextSize > 0)
  {
    size_t w_size = (size_t)size * nextSize;
    size_t out_state_size = (size_t)batchSize * nextSize;

    total += pad16(w_size);           // W
    total += pad16(nextSize);         // b
    total += pad16(out_state_size) * 3; // mu, preact, feedbackError
    total += pad16(w_size);           // E (feedback alignment, same shape as W)
    total += pad16(nextSize);         // biasGradScratch

    // Always allocated, regardless of optimizer, so switching to Adam/AdamW after Compile() stays
    // safe.
    total += pad16(w_size) * 3;   // grad_W, m_W, v_W
    total += pad16(nextSize) * 3; // grad_b, m_b, v_b
    total += pad16(1) * 2;        // t_device, lr_device
  }

  return total;
}

template <typename ArenaT> void GaussSeidelPCLayer::BindMemory(ArenaT& arena)
{
  size_t own_state_size = (size_t)batchSize * size;

  z = arena.AllocateFloats(own_state_size);
  e = arena.AllocateFloats(own_state_size);
  dz_dt = arena.AllocateFloats(own_state_size);

  ArenaZero<ArenaT>(backend.get(), z, own_state_size);
  ArenaZero<ArenaT>(backend.get(), e, own_state_size);
  ArenaZero<ArenaT>(backend.get(), dz_dt, own_state_size);
  if (nextSize == 0)
  {
    rowEnergies = arena.AllocateFloats(batchSize);
    ArenaZero<ArenaT>(backend.get(), rowEnergies, batchSize);
  }

  if (nextSize > 0)
  {
    size_t w_size = (size_t)size * nextSize;
    size_t out_state_size = (size_t)batchSize * nextSize;

    W = arena.AllocateFloats(w_size);
    b = arena.AllocateFloats(nextSize);
    mu = arena.AllocateFloats(out_state_size);
    preact = arena.AllocateFloats(out_state_size);
    feedbackError = arena.AllocateFloats(out_state_size);
    E = arena.AllocateFloats(w_size);
    biasGradScratch = arena.AllocateFloats(nextSize);

    ArenaZero<ArenaT>(backend.get(), b, nextSize);
    ArenaZero<ArenaT>(backend.get(), mu, out_state_size);
    ArenaZero<ArenaT>(backend.get(), preact, out_state_size);
    ArenaZero<ArenaT>(backend.get(), feedbackError, out_state_size);
    ArenaZero<ArenaT>(backend.get(), E, w_size);
    ArenaZero<ArenaT>(backend.get(), biasGradScratch, nextSize);

    // Always allocated; see GetRequiredFloats().
    BindAdamState(arena, backend.get(), w_size, grad_W, m_W, v_W);
    BindAdamState(arena, backend.get(), nextSize, grad_b, m_b, v_b);
    BindLearningRateState(arena, backend.get(), t_device, lr_device, lr);
  }
  else
  {
    W = nullptr;
    b = nullptr;
    mu = nullptr;
    preact = nullptr;
    feedbackError = nullptr;
    E = nullptr;
    biasGradScratch = nullptr;
  }

  ReleaseLocalArenaIfForeign(localArena, arena);
}

std::map<std::string, TensorDescriptor> GaussSeidelPCLayer::GetStateDict() const
{
  return {{"W", {W, {(size_t)nextSize, (size_t)size}}},
          {"b", {b, {(size_t)nextSize}}},
          {"E", {E, {(size_t)nextSize, (size_t)size}}}};
}

std::map<std::string, TensorDescriptor> GaussSeidelPCLayer::GetOptimizerStateDict() const
{
  if (nextSize == 0)
    return {};
  return {{"weight.m", {m_W, {(size_t)nextSize, (size_t)size}}}, {"weight.v", {v_W, {(size_t)nextSize, (size_t)size}}},
          {"bias.m", {m_b, {(size_t)nextSize}}},   {"bias.v", {v_b, {(size_t)nextSize}}}};
}

std::map<std::string, int*> GaussSeidelPCLayer::GetOptimizerCounters() const
{
  if (nextSize == 0)
    return {};
  return {{"step", t_device}};
}

template void GaussSeidelPCLayer::BindMemory<MemoryArena>(MemoryArena& arena);
#if defined(DEEPITY_USE_CUDA)
template void GaussSeidelPCLayer::BindMemory<DeviceMemoryArena>(DeviceMemoryArena& arena);
#endif
} // namespace Deep
