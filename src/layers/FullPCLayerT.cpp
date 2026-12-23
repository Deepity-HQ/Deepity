#include "deepity/layers/FullPCLayerT.h"
#include "deepity/backend/CPUBackendT.h"
#include "deepity/utils/LayerBindHelpers.h"
#include "deepity/utils/Optimize.h"
#include "deepity/utils/QuantFormat.h"
#include "deepity/utils/RandomizeDistribution.h"
#include <cstring>
#include <utility>
#include <hwy/base.h>

namespace Deep
{
namespace
{
template <typename T, typename AccumT> void DeleteBackendT(IComputeBackendT<T, AccumT>* p)
{
  delete p;
}
template <typename T, typename AccumT> void NoOpDeleterT(IComputeBackendT<T, AccumT>*) {}
} // namespace

template <typename T, typename AccumT>
FullPCLayerT<T, AccumT>::FullPCLayerT(size_t size, size_t nextSize, size_t terminalSize,
                                      size_t batchSize, AccumT learningRate, AccumT inferenceRate,
                                      AccumT feedback, AccumT lmbda, ActivationType aType,
                                      ActivationType /*dType*/,
                                      IComputeBackendT<T, AccumT>* backend)
    : size(size)
    , nextSize(nextSize)
    , terminalSize(terminalSize)
    , batchSize(batchSize)
    , lr(learningRate)
    , ir(inferenceRate)
    , fl(feedback)
    , lmbda(lmbda)
    , activationType(aType)
    , backend(backend ? backend : new CPUBackendT<T, AccumT>(),
              backend ? &NoOpDeleterT<T, AccumT> : &DeleteBackendT<T, AccumT>)
{
  DynamicThread((int)batchSize);

  localArena = std::make_unique<MemoryArenaT<T>>(GetRequiredElements());
  BindMemory(*localArena);
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::SetLearningRate(AccumT learningRate) noexcept
{
  lr = learningRate;
  // Direct write, not backend->CopyFromHost(): lr_device is AccumT* and CopyFromHost() takes T*.
  // Valid because every templated backend is host-resident today (see
  // BindLearningRateStateT's comment for the CUDA caveat).
  lr_device = lr;
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::SetFeedbackRate(AccumT feedbackRate) noexcept
{
  fl = feedbackRate;
  fl_device = fl * a;
}

template <typename T, typename AccumT>
template <typename ArenaT>
void FullPCLayerT<T, AccumT>::BindMemory(ArenaT& arena)
{
  size_t own_state_size = batchSize * size;
  size_t out_state_size = batchSize * nextSize;
  size_t direct_size = size * terminalSize;

  // A rebind (Compile() after the constructor's bind) may skip buffers the first bind made; their old
  // pointers into the released local arena must not survive.
  cachedMu = cachedPreact = v = adjoint = nullptr;

  z = arena.Allocate(own_state_size);
  e = arena.Allocate(own_state_size);
  rowEnergies.assign(batchSize, AccumT(0));

  backend->Zero(z, own_state_size);
  backend->Zero(e, own_state_size);

  // grad_W/grad_b are SGD's scratch too; the moments and Psi's state exist only for Adam/AdamW.
  auto bindState = [](size_t n, bool adam, bool needGrad, std::vector<AccumT>& grad, std::vector<AccumT>& m,
                      std::vector<AccumT>& vv)
  {
    if (adam)
      BindAdamStateT(n, grad, m, vv);
    else
    {
      std::vector<AccumT>().swap(m);
      std::vector<AccumT>().swap(vv);
      if (needGrad)
        grad.assign(n, AccumT(0));
      else
        std::vector<AccumT>().swap(grad);
    }
  };

  if (nextSize > 0)
  {
    size_t w_size = size * nextSize;

    W = arena.Allocate(w_size);
    b = arena.Allocate(nextSize);
    mu = arena.Allocate(out_state_size);
    preact = arena.Allocate(out_state_size);
    derivScratch.assign(out_state_size, AccumT(0));
    feedbackError.assign(out_state_size, AccumT(0));
    proj.assign(out_state_size, AccumT(0));
    Psi = arena.Allocate(direct_size);
    feedbackScratch.assign(own_state_size, AccumT(0));

    backend->Zero(b, nextSize);
    backend->Zero(mu, out_state_size);
    backend->Zero(preact, out_state_size);
    backend->Zero(Psi, direct_size);

    if (NeedsMuCache())
    {
      cachedMu = arena.Allocate(out_state_size);
      cachedPreact = arena.Allocate(out_state_size);
      backend->Zero(cachedMu, out_state_size);
      backend->Zero(cachedPreact, out_state_size);
    }
    if (NeedsMomentum())
    {
      v = arena.Allocate(own_state_size);
      backend->Zero(v, own_state_size);
    }
    if (NeedsAdjoint())
    {
      adjoint = arena.Allocate(own_state_size);
      backend->Zero(adjoint, own_state_size);
    }

    bindState(w_size, NeedsAdam(opt), true, grad_W, m_W, v_W);
    bindState(nextSize, NeedsAdam(opt), true, grad_b, m_b, v_b);
    BindLearningRateStateT(t_device, lr_device, lr);

    bindState(direct_size, NeedsAdam(optPsi), false, grad_Psi, m_Psi, v_Psi);
    BindLearningRateStateT(tPsi_device, fl_device, fl * a); // as SetFeedbackRate() does
  }

  if (useBidirectional)
  {
    if (nextSize == 0)
      feedbackScratch.assign(own_state_size, AccumT(0)); // receives the layer below's down-feedback
    else
    {
      const size_t wd_size = size * nextSize;
      Wd = arena.Allocate(wd_size);
      bd = arena.Allocate(size);
      muDown = arena.Allocate(own_state_size);
      preactDown = arena.Allocate(own_state_size);
      eDown = arena.Allocate(own_state_size);
      derivScratchDown.assign(own_state_size, AccumT(0));
      downDelta.assign(own_state_size, AccumT(0));
      backend->Zero(bd, size);
      backend->Zero(muDown, own_state_size);
      backend->Zero(preactDown, own_state_size);
      backend->Zero(eDown, own_state_size);
      bindState(wd_size, NeedsAdam(opt), true, grad_Wd, m_Wd, v_Wd);
      bindState(size, NeedsAdam(opt), true, grad_bd, m_bd, v_bd);
    }
  }

  ReleaseLocalArenaIfForeignT<T>(localArena, arena);
}

template <typename T, typename AccumT>
size_t FullPCLayerT<T, AccumT>::GetRequiredElements() const noexcept
{
  // Padding granularity in elements, not a hardcoded 16: Allocate() rounds every call up to 64
  // BYTES, so the count must be 64/sizeof(T) (16 float, 8 double, 64 for a 1-byte T). Too small
  // undercounts for T under 4 bytes and throws "capacity exceeded" at runtime.
  constexpr size_t kAlignElems = (64 + sizeof(T) - 1) / sizeof(T);
  auto pad16 = [](size_t n) { return (n + kAlignElems - 1) & ~(kAlignElems - 1); };

  size_t total = 0;
  size_t own_state_size = batchSize * size;
  size_t direct_size = terminalSize * size;

  total += pad16(own_state_size) * 2;

  if (nextSize > 0)
  {
    size_t out_state_size = (size_t)batchSize * nextSize;
    size_t w_size = (size_t)size * nextSize;

    total += pad16(w_size);
    total += pad16(nextSize);
    total += pad16(out_state_size); // mu
    total += pad16(out_state_size); // preact
    total += pad16(direct_size);

    if (NeedsMuCache())
      total += pad16(out_state_size) * 2; // cachedMu, cachedPreact
    if (NeedsMomentum())
      total += pad16(own_state_size);
    if (NeedsAdjoint())
      total += pad16(own_state_size);

    // Adam's moment vectors and the learning-rate scalars live outside the arena.
    if (useBidirectional)
      total += pad16((size_t)size * nextSize) + pad16(size) + pad16(own_state_size) * 3;
  }

  return total;
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::RandomizeWeights(std::mt19937& seedGenerator,
                                               const char* distribution) noexcept
{
  muFresh = false;
  if (nextSize == 0)
    return;

  std::uniform_int_distribution<uint32_t> seedDist;
  size_t Wsz = size * nextSize;
  size_t Psisz = terminalSize * size;

  AccumT limit = useMuPCInit ? AccumT(1) : std::sqrt(AccumT(2) / AccumT(size + nextSize));
  AccumT limPsi = std::sqrt(AccumT(2) / AccumT(size + terminalSize));

  uint32_t seedW = seedDist(seedGenerator);
  uint32_t seedPsi = seedDist(seedGenerator);
  // Drawn last and only when bPC is on, so a plain layer's seed sequence is unchanged.
  uint32_t seedWd = useBidirectional ? seedDist(seedGenerator) : 0;

  RandomizeWithDistributionT<T, AccumT>(backend.get(), W, Wsz, distribution, seedW, AccumT(0),
                                        limit);
  backend->RandomizeNormal(Psi, Psisz, AccumT(0), limPsi, seedPsi);
  if (useBidirectional)
    RandomizeWithDistributionT<T, AccumT>(backend.get(), Wd, Wsz, distribution, seedWd, AccumT(0),
                                          std::sqrt(AccumT(2) / AccumT(size + nextSize)));
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::EnsureStateDictStaging() const noexcept
{
  hostW.resize(nextSize * size);
  hostB.resize(nextSize);
  hostPsi.resize((nextSize > 0 ? size : 0) * terminalSize);
  if (useBidirectional && nextSize > 0)
  {
    hostWd.resize(size * nextSize);
    hostBd.resize(size);
  }
}

template <typename T, typename AccumT>
std::map<std::string, TensorDescriptorT<T>> FullPCLayerT<T, AccumT>::GetStateDict() const
{
  EnsureStateDictStaging();
  std::map<std::string, TensorDescriptorT<T>> dict{
      {"W", {hostW.data(), std::vector<size_t>{nextSize, size}}},
      {"b", {hostB.data(), std::vector<size_t>{nextSize}}},
      {"Psi", {hostPsi.data(), std::vector<size_t>{nextSize > 0 ? size : 0, terminalSize}}}};
  if (useBidirectional && nextSize > 0)
  {
    dict["Wd"] = {hostWd.data(), std::vector<size_t>{size, nextSize}};
    dict["bd"] = {hostBd.data(), std::vector<size_t>{size}};
  }
  return dict;
}

template <typename T, typename AccumT>
std::map<std::string, TensorDescriptorT<AccumT>> FullPCLayerT<T, AccumT>::GetOptimizerStateDict() const
{
  if (nextSize == 0)
    return {};
  auto ptr = [](const std::vector<AccumT>& v) { return const_cast<AccumT*>(v.data()); };
  const std::vector<size_t> wShape{nextSize, size}, bShape{nextSize}, psiShape{size, terminalSize};
  std::map<std::string, TensorDescriptorT<AccumT>> dict;
  // Moments exist only for an Adam/AdamW optimizer chosen before Compile().
  if (!m_W.empty())
  {
    dict["weight.m"] = {ptr(m_W), wShape};
    dict["weight.v"] = {ptr(v_W), wShape};
    dict["bias.m"] = {ptr(m_b), bShape};
    dict["bias.v"] = {ptr(v_b), bShape};
  }
  if (!m_Psi.empty())
  {
    dict["psi.m"] = {ptr(m_Psi), psiShape};
    dict["psi.v"] = {ptr(v_Psi), psiShape};
  }
  if (useBidirectional && !m_Wd.empty())
  {
    const std::vector<size_t> wdShape{size, nextSize}, bdShape{size};
    dict["down_weight.m"] = {ptr(m_Wd), wdShape};
    dict["down_weight.v"] = {ptr(v_Wd), wdShape};
    dict["down_bias.m"] = {ptr(m_bd), bdShape};
    dict["down_bias.v"] = {ptr(v_bd), bdShape};
  }
  return dict;
}

template <typename T, typename AccumT>
std::map<std::string, int*> FullPCLayerT<T, AccumT>::GetOptimizerCounters() const
{
  if (nextSize == 0)
    return {};
  return {{"step", const_cast<int*>(&t_device)}, {"psi_step", const_cast<int*>(&tPsi_device)}};
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::SyncStateDictFromDevice() const
{
  if (nextSize == 0)
    return;
  EnsureStateDictStaging();
  backend->CopyToHost(hostW.data(), W, hostW.size());
  backend->CopyToHost(hostB.data(), b, hostB.size());
  backend->CopyToHost(hostPsi.data(), Psi, hostPsi.size());
  if (useBidirectional)
  {
    backend->CopyToHost(hostWd.data(), Wd, hostWd.size());
    backend->CopyToHost(hostBd.data(), bd, hostBd.size());
  }
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::SyncStateDictToDevice()
{
  if (nextSize == 0)
    return;
  backend->CopyFromHost(W, hostW.data(), hostW.size());
  backend->CopyFromHost(b, hostB.data(), hostB.size());
  backend->CopyFromHost(Psi, hostPsi.data(), hostPsi.size());
  if (useBidirectional)
  {
    backend->CopyFromHost(Wd, hostWd.data(), hostWd.size());
    backend->CopyFromHost(bd, hostBd.data(), hostBd.size());
  }
}

template <typename T, typename AccumT>
AccumT FullPCLayerT<T, AccumT>::CalculateState(bool needEnergy) noexcept
{
  const size_t N = batchSize * size;

  if (layerBelow == nullptr)
  {
    backend->Zero(e, N);
    if (nextSize > 0 && !std::exchange(muFresh, false))
      ComputeMuOnly();
    return useBidirectional ? ComputeDownError(needEnergy) : AccumT(0);
  }

  // The energy is 1/2 |e|^2, or a log-loss when useCrossEntropy is on: not comparable across
  // the two modes.
  AccumT totalEnergy(0);
  if (useCrossEntropy)
  {
    if (needEnergy)
      totalEnergy = backend->ComputeSoftmaxCrossEntropyErrorAndEnergy(
          e, z, layerBelow->mu, batchSize, size, rowEnergies.data());
    else
      backend->ComputeSoftmaxCrossEntropyError(e, z, layerBelow->mu, batchSize, size);
  }
  else if (needEnergy)
  {
    totalEnergy = backend->ComputeErrorAndEnergy(e, z, layerBelow->mu, N);
  }
  else
  {
    backend->ComputeError(e, z, layerBelow->mu, N);
  }

  if (nextSize > 0 && !std::exchange(muFresh, false))
    ComputeMuOnly();

  if (useBidirectional)
  {
    backend->Scale(e, N, alphaDisc);
    totalEnergy = totalEnergy * alphaDisc + ComputeDownError(needEnergy);
  }

  return totalEnergy;
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::ComputeMuOnly() noexcept
{
  if (nextSize == 0)
    return;

  size_t Nout = batchSize * nextSize;

  if (isClamped && muCacheValid)
  {
    backend->Copy(mu, cachedMu, Nout);
    backend->Copy(preact, cachedPreact, Nout);
    return;
  }

  backend->MatMul(
      /*transA=*/false,
      /*transB=*/true,
      (int)batchSize,
      (int)nextSize,
      (int)size,
      a,
      z,
      (int)size,
      W,
      (int)size,
      AccumT(0),
      mu,
      (int)nextSize);

  backend->AddBiasBroadcast(mu, b, batchSize, nextSize);

  backend->Copy(preact, mu, Nout);
  backend->Activation(activationType, mu, Nout);

  if (useResidual)
    backend->AxpyInto(mu, z, Nout, AccumT(1));

  if (isClamped && cachedMu)
  {
    backend->Copy(cachedMu, mu, Nout);
    backend->Copy(cachedPreact, preact, Nout);
    muCacheValid = true;
  }
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::UpdateState() noexcept
{
  muFresh = false;
  size_t N = (size_t)batchSize * size;

  if (isClamped)
    return;

  if (useCrossEntropy)
    return;

  if (layerAbove != nullptr && nextSize > 0)
  {
    const T* e_above = layerAbove->GetErrors();

    bool topDownMeaningless = layerAbove->GetCrossEntropy() && !layerAbove->IsClamped();

    if (topDownMeaningless)
    {
      backend->AxpyInto(z, e, N, -ir);
    }
    else
    {
      size_t Nout = (size_t)batchSize * nextSize;

      ActivationType dType = ToDerivativeType(activationType);
      backend->ActivationDerivativeIntoAccum(dType, derivScratch.data(), preact, Nout);
      backend->MultiplyIntoAccum(feedbackError.data(), e_above, derivScratch.data(), Nout);

      backend->MatMulAccumMixed(
          /*transA=*/false,
          /*transB=*/false,
          (int)batchSize,
          (int)size,
          (int)nextSize,
          a,
          feedbackError.data(),
          (int)nextSize,
          W,
          (int)size,
          AccumT(0),
          feedbackScratch.data(),
          (int)size);

      if (useBidirectional)
      {
        backend->AxpyIntoAccum(feedbackScratch.data(), eDown, N, AccumT(-1));
        if (layerBelow != nullptr)
          layerBelow->AccumulateDownFeedback(feedbackScratch.data(), AccumT(1));
      }

      if (useMomentum)
      {
        backend->AxpyIntoAccum(feedbackScratch.data(), e, N, AccumT(-1));
        backend->Scale(v, N, momentumBeta);
        backend->AxpyIntoFromAccum(v, feedbackScratch.data(), N, AccumT(1) - momentumBeta);
        backend->AxpyInto(z, v, N, ir);
      }
      else
      {
        backend->AxpyIntoAccum(feedbackScratch.data(), e, N, AccumT(-1));
        backend->AxpyIntoFromAccum(z, feedbackScratch.data(), N, ir);
      }

      if (useResidual)
        backend->AxpyInto(z, e_above, N, ir);
    }
  }
  else
  {
    backend->AxpyInto(z, e, N, -ir);
    if (useBidirectional && layerBelow != nullptr)
    {
      layerBelow->AccumulateDownFeedback(feedbackScratch.data(), AccumT(0));
      backend->AxpyIntoFromAccum(z, feedbackScratch.data(), N, ir);
    }
  }
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::UpdateWeights() noexcept
{
  muFresh = false;
  if (layerAbove == nullptr || nextSize == 0)
    return;

  size_t Nout = (size_t)batchSize * nextSize;
  const T* e_above = layerAbove->GetErrors();

  ActivationType dType = ToDerivativeType(activationType);
  backend->ActivationDerivativeIntoAccum(dType, derivScratch.data(), preact, Nout);
  backend->MultiplyIntoAccum(feedbackError.data(), e_above, derivScratch.data(), Nout);
  // The DFA error (already scaled by f') joins the local one, so W and b take one optimizer step.
  if (dfaPending)
  {
    for (size_t i = 0; i < Nout; ++i)
      feedbackError[i] += proj[i];
    dfaPending = false;
  }
  const AccumT* local_grad = feedbackError.data();

  // local_grad's per-batch reduction into grad_b: AccumT to AccumT, no decode needed (SumRows()
  // and SumRowsAccum() expect a T* src), so it is inlined here rather than adding a third
  // backend method.
  auto sumRowsIntoGradB = [&]()
  {
    std::fill(grad_b.begin(), grad_b.begin() + nextSize, AccumT(0));
    for (size_t bi = 0; bi < batchSize; ++bi)
      for (size_t i = 0; i < nextSize; ++i)
        grad_b[i] += local_grad[bi * nextSize + i];
  };

  switch (opt)
  {
  case OptimizerType::SGD:
  {
    if (lmbda > AccumT(0))
      backend->Scale(W, (size_t)nextSize * size, AccumT(1) - lmbda);

    // Computed into grad_W/grad_b (Adam's buffers, free as scratch under SGD), then applied with
    // AxpyIntoFromAccum: MatMulAccumMixed() cannot blend an AccumT operand into an existing T*
    // (beta != 0). That one call is also the only re-quantization into W/b, same as AdamStep().
    backend->MatMulAccumMixed(
        /*transA=*/true,
        /*transB=*/false,
        (int)nextSize,
        (int)size,
        (int)batchSize,
        AccumT(1),
        local_grad,
        (int)nextSize,
        z,
        (int)size,
        AccumT(0),
        grad_W.data(),
        (int)size);
    backend->AxpyIntoFromAccum(W, grad_W.data(), (size_t)nextSize * size,
                               a * lr / AccumT(batchSize));

    sumRowsIntoGradB();
    backend->AxpyIntoFromAccum(b, grad_b.data(), nextSize, lr / AccumT(batchSize));

    break;
  }
  case OptimizerType::ADAM:
  case OptimizerType::ADAMW:
  {
    backend->IncrementCounter(&t_device);

    size_t num_weights = (size_t)nextSize * size;
    AccumT adam_scale = AccumT(-1) * a;

    backend->MatMulAccumMixed(
        /*transA=*/true,
        /*transB=*/false,
        (int)nextSize,
        (int)size,
        (int)batchSize,
        adam_scale,
        local_grad,
        (int)nextSize,
        z,
        (int)size,
        AccumT(0),
        grad_W.data(),
        (int)size);

    sumRowsIntoGradB();
    // Direct negate, not backend->Scale(): grad_b is AccumT*, and
    // Scale() takes T* -- same host-resident-AccumT-scratch caveat as
    // SetLearningRate()'s own comment above.
    for (size_t i = 0; i < nextSize; ++i)
      grad_b[i] = -grad_b[i];

    if (opt == OptimizerType::ADAMW)
      backend->AdamWStep(W, grad_W.data(), m_W.data(), v_W.data(), num_weights, &t_device,
                         &lr_device, lmbda);
    else
      backend->AdamStep(W, grad_W.data(), m_W.data(), v_W.data(), num_weights, &t_device,
                        &lr_device);

    backend->AdamStep(b, grad_b.data(), m_b.data(), v_b.data(), nextSize, &t_device, &lr_device);
    break;
  }
  }

  // bPC's top-down weights take the place of DKP's direct feedback, so Psi stays untouched.
  if (useBidirectional)
  {
    UpdateDownWeights();
    return;
  }

  switch (optPsi)
  {
  case OptimizerType::SGD:
  {
    backend->MatMul(
        /*transA=*/true,
        /*transB=*/false,
        (int)size,
        (int)terminalSize,
        (int)batchSize,
        fl * a / AccumT(batchSize),
        z,
        (int)size,
        terminalLayer->GetErrors(),
        (int)terminalSize,
        AccumT(1),
        Psi,
        (int)terminalSize);
    break;
  }
  case OptimizerType::ADAMW:
  case OptimizerType::ADAM:
  {
    backend->IncrementCounter(&tPsi_device);

    size_t num_weights_psi = size * terminalSize;
    AccumT adam_scale = AccumT(-1);

    backend->MatMulAccum(
        /*transA=*/true,
        /*transB=*/false,
        (int)size,
        (int)terminalSize,
        (int)batchSize,
        adam_scale,
        z,
        (int)size,
        terminalLayer->GetErrors(),
        (int)terminalSize,
        AccumT(0),
        grad_Psi.data(),
        (int)terminalSize);

    if (optPsi == OptimizerType::ADAMW)
      backend->AdamWStep(Psi, grad_Psi.data(), m_Psi.data(), v_Psi.data(), num_weights_psi,
                         &tPsi_device, &fl_device, lmbda);
    else
      backend->AdamStep(Psi, grad_Psi.data(), m_Psi.data(), v_Psi.data(), num_weights_psi,
                        &tPsi_device, &fl_device);

    break;
  }
  }
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::ComputeDownMu() noexcept
{
  if (!useBidirectional || nextSize == 0)
    return;

  const size_t N = batchSize * size;
  backend->MatMul(
      /*transA=*/false,
      /*transB=*/true,
      (int)batchSize,
      (int)size,
      (int)nextSize,
      AccumT(1),
      layerAbove->GetBeliefs(),
      (int)nextSize,
      Wd,
      (int)nextSize,
      AccumT(0),
      muDown,
      (int)size);
  backend->AddBiasBroadcast(muDown, bd, batchSize, size);
  backend->Copy(preactDown, muDown, N);
  backend->Activation(downActivation, muDown, N);
}

template <typename T, typename AccumT>
AccumT FullPCLayerT<T, AccumT>::ComputeDownError(bool needEnergy) noexcept
{
  if (!useBidirectional || nextSize == 0)
    return AccumT(0);

  const size_t N = batchSize * size;
  ComputeDownMu();

  AccumT energy(0);
  if (needEnergy)
    energy = alphaGen * backend->ComputeErrorAndEnergy(eDown, z, muDown, N);
  else
    backend->ComputeError(eDown, z, muDown, N);
  backend->Scale(eDown, N, alphaGen);

  backend->ActivationDerivativeIntoAccum(ToDerivativeType(downActivation), derivScratchDown.data(),
                                         preactDown, N);
  backend->MultiplyIntoAccum(downDelta.data(), eDown, derivScratchDown.data(), N);
  return energy;
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::AccumulateDownFeedback(AccumT* dst, AccumT beta) noexcept
{
  backend->MatMulAccumMixed(
      /*transA=*/false,
      /*transB=*/false,
      (int)batchSize,
      (int)nextSize,
      (int)size,
      AccumT(1),
      downDelta.data(),
      (int)size,
      Wd,
      (int)nextSize,
      beta,
      dst,
      (int)nextSize);
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::UpdateDownWeights() noexcept
{
  if (layerAbove == nullptr || nextSize == 0)
    return;

  // Unlike W, Wd carries no muPC scale `a`: the paper defines no generative direction, so it is
  // left unscaled on purpose (see ComputeDownMu(), which matches).
  const size_t wdSize = size * nextSize;
  const T* zAbove = layerAbove->GetBeliefs();

  auto sumRowsIntoGradBd = [&]()
  {
    std::fill(grad_bd.begin(), grad_bd.begin() + size, AccumT(0));
    for (size_t bi = 0; bi < batchSize; ++bi)
      for (size_t i = 0; i < size; ++i)
        grad_bd[i] += downDelta[bi * size + i];
  };

  switch (opt)
  {
  case OptimizerType::SGD:
  {
    if (lmbda > AccumT(0))
      backend->Scale(Wd, wdSize, AccumT(1) - lmbda);
    backend->MatMulAccumMixed(
        /*transA=*/true, /*transB=*/false, (int)size, (int)nextSize, (int)batchSize, AccumT(1),
        downDelta.data(), (int)size, zAbove, (int)nextSize, AccumT(0), grad_Wd.data(),
        (int)nextSize);
    backend->AxpyIntoFromAccum(Wd, grad_Wd.data(), wdSize, lr / AccumT(batchSize));
    sumRowsIntoGradBd();
    backend->AxpyIntoFromAccum(bd, grad_bd.data(), size, lr / AccumT(batchSize));
    break;
  }
  case OptimizerType::ADAM:
  case OptimizerType::ADAMW:
  {
    // UpdateWeights() already advanced t_device for this step.
    backend->MatMulAccumMixed(
        /*transA=*/true, /*transB=*/false, (int)size, (int)nextSize, (int)batchSize, AccumT(-1),
        downDelta.data(), (int)size, zAbove, (int)nextSize, AccumT(0), grad_Wd.data(),
        (int)nextSize);
    sumRowsIntoGradBd();
    for (size_t i = 0; i < size; ++i)
      grad_bd[i] = -grad_bd[i];

    if (opt == OptimizerType::ADAMW)
      backend->AdamWStep(Wd, grad_Wd.data(), m_Wd.data(), v_Wd.data(), wdSize, &t_device,
                         &lr_device, lmbda);
    else
      backend->AdamStep(Wd, grad_Wd.data(), m_Wd.data(), v_Wd.data(), wdSize, &t_device,
                        &lr_device);
    backend->AdamStep(bd, grad_bd.data(), m_bd.data(), v_bd.data(), size, &t_device, &lr_device);
    break;
  }
  }
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::DirectFeedbackUpdate() noexcept
{
  muFresh = false;
  if (FeedbackOff() || layerAbove == nullptr || layerAbove->GetDirectFeedbackWeights() == nullptr)
    return;

  backend->MatMulAccum(
      /*transA=*/false,
      /*transB=*/true,
      (int)batchSize,
      (int)nextSize,
      (int)terminalSize,
      AccumT(1),
      terminalLayer->GetErrors(),
      (int)terminalSize,
      layerAbove->GetDirectFeedbackWeights(),
      (int)terminalSize,
      AccumT(0),
      proj.data(),
      (int)nextSize);

  {
    size_t Nout = (size_t)batchSize * nextSize;
    ActivationType dType = ToDerivativeType(activationType);
    backend->ActivationDerivativeIntoAccum(dType, derivScratch.data(), preact, Nout);
    // Pure AccumT*AccumT elementwise, both operands already decoded by
    // the calls above -- inlined rather than adding a third backend
    // method for a product that never touches storage type T.
    for (size_t i = 0; i < Nout; ++i)
      proj[i] *= derivScratch[i];
  }

  if (feedbackThroughOptimizer)
  {
    dfaPending = true; // UpdateWeights() applies it
    return;
  }

  // No optimizer decays this raw accumulate, so it gets its own 1-lmbda decay or W drifts without
  // bound; gated on fl != 0 so DKP-off is unchanged. Under SGD this stacks with UpdateWeights()'s
  // decay, so W decays twice per batch (tested on the float layer: no harm).
  if (lmbda > AccumT(0) && fl != AccumT(0))
    backend->Scale(W, (size_t)nextSize * size, AccumT(1) - lmbda);

  // Same grad_W-as-scratch + AxpyIntoFromAccum restructuring as UpdateWeights()'s SGD branch:
  // proj is AccumT, and MatMulAccumMixed() cannot blend it into W with a single GEMM
  // (beta != 0).
  backend->MatMulAccumMixed(
      /*transA=*/true,
      /*transB=*/false,
      (int)nextSize,
      (int)size,
      (int)batchSize,
      AccumT(1),
      proj.data(),
      (int)nextSize,
      z,
      (int)size,
      AccumT(0),
      grad_W.data(),
      (int)size);
  backend->AxpyIntoFromAccum(W, grad_W.data(), (size_t)nextSize * size, fl * a / AccumT(batchSize));
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::ReconstructBelief() noexcept
{
  muFresh = false;
  if (layerBelow == nullptr)
    return;

  const size_t N = batchSize * size;
  backend->Copy(z, layerBelow->GetMu(), N);
  backend->AxpyInto(z, e, N, AccumT(1));
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::ComputeAdjoint(const T* adjointAbove,
                                             AccumT adjointAboveScale) noexcept
{
  if (layerAbove == nullptr || nextSize == 0)
    return;

  const size_t N = batchSize * size;
  const size_t Nout = batchSize * nextSize;

  ActivationType dType = ToDerivativeType(activationType);
  backend->ActivationDerivativeIntoAccum(dType, derivScratch.data(), preact, Nout);
  backend->MultiplyIntoAccum(feedbackError.data(), adjointAbove, derivScratch.data(), Nout);

  // adjoint stays T* (ePC precision is a known, deferred gap, see the `v`/`adjoint` members), so
  // the AccumT result lands in feedbackScratch (free here: ComputeAdjoint() only runs from
  // EPCStep(), never alongside UpdateState()) and is re-encoded into adjoint afterward.
  backend->MatMulAccumMixed(
      /*transA=*/false,
      /*transB=*/false,
      (int)batchSize,
      (int)size,
      (int)nextSize,
      a * adjointAboveScale,
      feedbackError.data(),
      (int)nextSize,
      W,
      (int)size,
      AccumT(0),
      feedbackScratch.data(),
      (int)size);
  for (size_t i = 0; i < N; ++i)
    adjoint[i] = hwy::ConvertScalarTo<T>(feedbackScratch[i]);

  if (useResidual)
    backend->AxpyInto(adjoint, adjointAbove, N, adjointAboveScale);
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::UpdateErrorEPC() noexcept
{
  if (isClamped)
    return;

  const size_t N = batchSize * size;
  backend->Scale(e, N, AccumT(1) - ir);
  backend->AxpyInto(e, adjoint, N, -ir);
}

template <typename T, typename AccumT>
void FullPCLayerT<T, AccumT>::ClampState(const std::vector<T>& inputData) noexcept
{
  size_t copyElements = (std::min)(inputData.size(), (size_t)(batchSize * size));
  backend->CopyFromHost(z, inputData.data(), copyElements);
  isClamped = true;
  muCacheValid = false;
  muFresh = false;
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::UnclampState() noexcept
{
  isClamped = false;
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::ResetState() noexcept
{
  muFresh = false;
  size_t N = (size_t)batchSize * size;
  backend->Zero(z, N);
  backend->Zero(e, N);
  if (v)
    backend->Zero(v, N);
  if (eDown)
    backend->Zero(eDown, N);
}

template <typename T, typename AccumT> void FullPCLayerT<T, AccumT>::ResetMomentum() noexcept
{
  if (v)
    backend->Zero(v, (size_t)batchSize * size);
}

template class FullPCLayerT<float, float>;
template void FullPCLayerT<float, float>::BindMemory<MemoryArenaT<float>>(
    MemoryArenaT<float>& arena);

template class FullPCLayerT<double, double>;
template void FullPCLayerT<double, double>::BindMemory<MemoryArenaT<double>>(
    MemoryArenaT<double>& arena);

// Fp4E2M1Value pairs with AccumT=float, never the default AccumT=T --
// see CPUBackendT.cpp's own explicit-instantiation comment for why.
template class FullPCLayerT<Fp4E2M1Value, float>;
template void FullPCLayerT<Fp4E2M1Value, float>::BindMemory<MemoryArenaT<Fp4E2M1Value>>(
    MemoryArenaT<Fp4E2M1Value>& arena);

// Same AccumT=float pairing for half precision: a float16 shadow accumulator would defeat the
// point of accumulating wider than storage.
template class FullPCLayerT<hwy::float16_t, float>;
template void FullPCLayerT<hwy::float16_t, float>::BindMemory<MemoryArenaT<hwy::float16_t>>(
    MemoryArenaT<hwy::float16_t>& arena);

// The three posit formats, same AccumT=float pairing as Fp4E2M1Value.
template class FullPCLayerT<Posit4_0Value, float>;
template void FullPCLayerT<Posit4_0Value, float>::BindMemory<MemoryArenaT<Posit4_0Value>>(
    MemoryArenaT<Posit4_0Value>& arena);

template class FullPCLayerT<Posit4_1Value, float>;
template void FullPCLayerT<Posit4_1Value, float>::BindMemory<MemoryArenaT<Posit4_1Value>>(
    MemoryArenaT<Posit4_1Value>& arena);

template class FullPCLayerT<Posit4_2Value, float>;
template void FullPCLayerT<Posit4_2Value, float>::BindMemory<MemoryArenaT<Posit4_2Value>>(
    MemoryArenaT<Posit4_2Value>& arena);

#if defined(DEEPITY_USE_CUDA)
template void FullPCLayerT<float, float>::BindMemory<DeviceMemoryArenaT<float, float>>(
    DeviceMemoryArenaT<float, float>& arena);
template void FullPCLayerT<double, double>::BindMemory<DeviceMemoryArenaT<double, double>>(
    DeviceMemoryArenaT<double, double>& arena);

// Compile()'s GPU branch instantiates BindMemory<DeviceMemoryArenaT<T, AccumT>> for every T,
// though CreateBackendT throws first for all but float/double. These are dead at runtime but
// must still LINK, or the quantized instantiations fail with "undefined symbol" under CUDA.
template void FullPCLayerT<Fp4E2M1Value, float>::BindMemory<DeviceMemoryArenaT<Fp4E2M1Value, float>>(
    DeviceMemoryArenaT<Fp4E2M1Value, float>& arena);
template void
FullPCLayerT<hwy::float16_t, float>::BindMemory<DeviceMemoryArenaT<hwy::float16_t, float>>(
    DeviceMemoryArenaT<hwy::float16_t, float>& arena);
template void FullPCLayerT<Posit4_0Value, float>::BindMemory<DeviceMemoryArenaT<Posit4_0Value, float>>(
    DeviceMemoryArenaT<Posit4_0Value, float>& arena);
template void FullPCLayerT<Posit4_1Value, float>::BindMemory<DeviceMemoryArenaT<Posit4_1Value, float>>(
    DeviceMemoryArenaT<Posit4_1Value, float>& arena);
template void FullPCLayerT<Posit4_2Value, float>::BindMemory<DeviceMemoryArenaT<Posit4_2Value, float>>(
    DeviceMemoryArenaT<Posit4_2Value, float>& arena);
#endif
} // namespace Deep
