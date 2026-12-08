#pragma once
#include <deepity/utils/RandomizeDistribution.h>
#include <deepity/backend/BackendT.h>
#include <deepity/layers/ConvPCLayerT.h>
#include <deepity/utils/DeviceMemoryArena.h>
#include <deepity/utils/MemoryArena.h>
#include <memory>
#include <random>
#include <vector>

/**
 * @file ConvPCNetworkT.h
 * @brief Templated counterpart to ConvPCNetwork, over the same
 * `T`/`AccumT` pair as ConvPCLayerT. Has no CUDA graph capture path.
 */

namespace Deep
{
/// @brief Templated counterpart to ConvPCNetwork.
template <typename T, typename AccumT = T> class ConvPCNetworkT
{
public:
  using ElementType = T;

  explicit ConvPCNetworkT(int batchSize, DeviceType device = DeviceType::DEVICE_CPU)
      : device(device)
      , batchSize(batchSize)
  {
    backend = CreateBackendT<T, AccumT>(device);
  }
  ~ConvPCNetworkT() = default;

  ConvPCNetworkT(const ConvPCNetworkT&) = delete;
  ConvPCNetworkT& operator=(const ConvPCNetworkT&) = delete;

  /// @brief Adds a convolutional layer. Pass outChannels=0 to mark a
  /// terminal layer (no outgoing prediction).
  void AddLayer(int inChannels, int outChannels, int inHeight, int inWidth, int kernelH,
               int kernelW, int strideH = 1, int strideW = 1, int padH = 0, int padW = 0,
               AccumT lr = AccumT(1e-6), AccumT ir = AccumT(0.1), AccumT pr = AccumT(0.01),
               AccumT lmbda = AccumT(1e-2), ActivationType aType = ActivationType::RELU,
               ActivationType dType = ActivationType::dRELU)
  {
    auto l = std::make_unique<ConvPCLayerT<T, AccumT>>(inChannels, outChannels, inHeight, inWidth,
                                                       kernelH, kernelW, strideH, strideW, padH,
                                                       padW, batchSize, lr, ir, pr, lmbda, aType,
                                                       dType, backend.get());

    if (!layers.empty())
    {
      layers.back()->SetLayerAbove(l.get());
      l->SetLayerBelow(layers.back().get());
    }
    layers.push_back(std::move(l));
  }

  void SetOptimizer(OptimizerType opt) noexcept
  {
    pendingOpt = opt;
  }

  void Compile()
  {
    for (auto& l : layers)
      l->SetOptimizer(pendingOpt);

    size_t total = 0;
    for (auto& l : layers)
      total += l->GetRequiredElements();

    if (device == DeviceType::DEVICE_CPU)
    {
      cpuArena = std::make_unique<MemoryArenaT<T>>(total);
      for (auto& l : layers)
        l->BindMemory(*cpuArena);
    }
#if defined(DEEPITY_USE_CUDA)
    else
    {
      backend->PrepareForBatchSize(batchSize);
      gpuArena = std::make_unique<DeviceMemoryArenaT<T, AccumT>>(backend.get(), total);
      for (auto& l : layers)
        l->BindMemory(*gpuArena);
      for (auto& l : layers)
        l->PrepareConvWorkspace();
    }
#endif
  }

  void RandomizeWeights(std::mt19937& rng, const char* distribution = "normal")
  {
    ValidateDistribution(distribution);
    for (auto& l : layers)
      l->RandomizeWeights(rng, distribution);
  }
  void ResetState() noexcept
  {
    for (auto& l : layers)
      l->ResetState();
  }

  void Clamp(const std::vector<T>& input) noexcept
  {
    layers.front()->ClampState(input);
  }

  AccumT CalculateState(bool needEnergy = true) noexcept
  {
    AccumT e(0);
    for (auto& l : layers)
      e += l->CalculateState(needEnergy);
    return needEnergy ? e : AccumT(0);
  }
  void UpdateState() noexcept
  {
    for (auto& l : layers)
      l->UpdateState();
  }
  /// @brief Re-centers every non-terminal layer's W rows after each UpdateWeights().
  /// Off by default.
  void SetCenterWeights(bool enabled) noexcept
  {
    if (enabled == centerWeights)
      return;
    centerWeights = enabled;
  }

  void UpdateWeights() noexcept
  {
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->UpdateWeights();
    if (centerWeights)
      for (size_t i = 0; i + 1 < layers.size(); ++i)
        layers[i]->CenterWeights();
  }
  /// @brief Applies precision updates to every non-terminal layer. Not
  /// called automatically by TrainStep(); the caller invokes this
  /// explicitly when desired.
  void UpdatePrecision() noexcept
  {
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->UpdatePrecision();
  }

  /// @brief Uses softmax cross-entropy error on the terminal layer only: its error becomes
  /// z - softmax(mu below) instead of the precision-weighted z - mu, and that layer's precision is
  /// held at 1. Off by default. The energy then is a log-loss, not comparable with the other mode.
  void SetUseCrossEntropy(bool enabled) noexcept
  {
    GetTerminalLayer()->SetCrossEntropy(enabled);
  }

  ConvPCLayerT<T, AccumT>* GetTerminalLayer() noexcept
  {
    return layers.back().get();
  }
  const std::vector<std::unique_ptr<ConvPCLayerT<T, AccumT>>>& GetLayers() const noexcept
  {
    return layers;
  }
  int GetBatchSize() const noexcept
  {
    return batchSize;
  }

  AccumT TrainStep(const std::vector<T>& x, const std::vector<T>& y, int inferenceSteps)
  {
    ResetState();
    Clamp(x);
    GetTerminalLayer()->ClampState(y);

    for (int t = 0; t < inferenceSteps; ++t)
    {
      CalculateState(false);
      UpdateState();
    }
    UpdateWeights();

    AccumT finalEnergy = CalculateState();
    GetTerminalLayer()->UnclampState();

    return finalEnergy;
  }

  std::vector<T> Predict(const std::vector<T>& x, int inferenceSteps)
  {
    ResetState();
    Clamp(x);

    for (int t = 0; t < inferenceSteps; ++t)
    {
      CalculateState(false);
      UpdateState();
    }

    // With cross-entropy the terminal would drift toward probabilities; report the logits it settles to.
    if (inferenceSteps > 0 && GetTerminalLayer()->GetCrossEntropy())
    {
      auto* below = layers[layers.size() - 2].get();
      below->ComputeMuOnly();
      backend->Copy(GetTerminalLayer()->GetBeliefs(), below->GetMu(), below->GetBatchSize() * below->GetOutputSize());
    }

    ConvPCLayerT<T, AccumT>* terminal = GetTerminalLayer();
    const T* beliefs = terminal->GetBeliefs();
    size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

    std::vector<T> result(count);
    backend->CopyToHost(result.data(), beliefs, count);
    return result;
  }

  void ProjectForward() noexcept
  {
    for (size_t i = 0; i + 1 < layers.size(); ++i)
    {
      layers[i]->ComputeMuOnly();
      layers[i]->MarkMuFresh(); // the first CalculateState() reuses this mu

      if (layers[i + 1]->IsClamped())
        continue;

      const T* mu = layers[i]->GetMu();
      T* nextZ = layers[i + 1]->GetBeliefs();
      size_t n = layers[i]->GetBatchSize() * layers[i]->GetOutputSize();

      backend->Copy(nextZ, mu, n);
    }
  }

  AccumT TrainStepWithProjection(const std::vector<T>& x, const std::vector<T>& y,
                                int inferenceSteps)
  {
    ResetState();
    Clamp(x);
    GetTerminalLayer()->ClampState(y);

    ProjectForward();
    for (int t = 0; t < inferenceSteps; ++t)
    {
      CalculateState(false);
      UpdateState();
    }
    UpdateWeights();

    AccumT finalEnergy = CalculateState();
    GetTerminalLayer()->UnclampState();

    return finalEnergy;
  }

  std::vector<T> PredictWithProjection(const std::vector<T>& x, int inferenceSteps)
  {
    ResetState();
    Clamp(x);
    // ProjectForward() leaves every error at exactly zero, so settling changes nothing.
    inferenceSteps = 0;

    ProjectForward();
    for (int t = 0; t < inferenceSteps; ++t)
    {
      CalculateState(false);
      UpdateState();
    }

    ConvPCLayerT<T, AccumT>* terminal = GetTerminalLayer();
    const T* beliefs = terminal->GetBeliefs();
    size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

    std::vector<T> result(count);
    backend->CopyToHost(result.data(), beliefs, count);
    return result;
  }

private:
  bool centerWeights = false;
  std::vector<std::unique_ptr<ConvPCLayerT<T, AccumT>>> layers;
  std::unique_ptr<IComputeBackendT<T, AccumT>> backend;
  DeviceType device;
  std::unique_ptr<MemoryArenaT<T>> cpuArena;
#if defined(DEEPITY_USE_CUDA)
  std::unique_ptr<DeviceMemoryArenaT<T, AccumT>> gpuArena;
#endif
  int batchSize;
  OptimizerType pendingOpt = OptimizerType::SGD;
};
} // namespace Deep
