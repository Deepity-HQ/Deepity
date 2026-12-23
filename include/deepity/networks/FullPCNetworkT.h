#pragma once
#include <deepity/utils/RandomizeDistribution.h>
#include <deepity/utils/LayerError.h>
#include <algorithm>
#include <cmath>
#include <deepity/backend/BackendT.h>
#include <deepity/layers/FullPCLayerT.h>
#include <deepity/utils/DenormalGuard.h>
#include <deepity/utils/DeviceMemoryArena.h>
#include <deepity/utils/MemoryArena.h>
#include <deepity/utils/Optimize.h>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @file FullPCNetworkT.h
 * @brief Templated counterpart to FullPCNetwork, over the same `T`
 * (storage) / `AccumT` (optimizer accumulator) pair as FullPCLayerT.
 */

namespace Deep
{
/// @brief Templated counterpart to FullPCNetwork.
template <typename T, typename AccumT = T>
class FullPCNetworkT
{
public:
  /// @brief This network's storage element type.
  using ElementType = T;

  /// @brief Constructs an empty network; add layers via AddLayer(),
  /// then Compile() before use.
  /// @param batchSize Fixed batch size for every layer.
  /// @param device Which device this network's layers run on.
  explicit FullPCNetworkT(int batchSize, DeviceType device = DeviceType::DEVICE_CPU)
      : device(device)
      , batchSize(batchSize)
  {
    backend = CreateBackendT<T, AccumT>(device);
  }
  ~FullPCNetworkT() = default;

  FullPCNetworkT(const FullPCNetworkT&) = delete;
  FullPCNetworkT& operator=(const FullPCNetworkT&) = delete;

  /// @brief Adds a layer to the network. See FullPCLayerT's own
  /// constructor doc comment for each parameter's meaning.
  void AddLayer(size_t size, size_t nextSize, size_t terminalSize, AccumT lr, AccumT ir, AccumT fl,
               AccumT lmbda, ActivationType aType, ActivationType dType)
  {
    auto l = std::make_unique<FullPCLayerT<T, AccumT>>(size, nextSize, terminalSize, batchSize, lr,
                                                       ir, fl, lmbda, aType, dType, backend.get());

    if (!layers.empty())
    {
      layers.back()->SetLayerAbove(l.get());
      l->SetLayerBelow(layers.back().get());
    }

    layers.push_back(std::move(l));
  }

  /// @brief Enables each layer's forward-scaling factor `a` and
  /// unit-variance weight init. Must be called before Compile() and
  /// RandomizeWeights().
  void SetUseMuPCScaling(bool enabled) noexcept
  {
    useMuPCScaling = enabled;
  }

  /// @brief Enables residual/skip connections on middle hidden layers.
  /// Requires every middle hidden layer to have the same width as its
  /// neighbor; Compile() throws std::invalid_argument otherwise.
  void SetUseResidualConnections(bool enabled) noexcept
  {
    useResidualConnections = enabled;
  }

  /// @brief Enables bidirectional PC (bPC, Oliviers, Tang & Bogacz, arXiv 2505.23415): every
  /// layer also learns top-down weights that predict its own state from the layer above, and
  /// the bottom-up and top-down errors are weighted by alphaDisc and alphaGen. Replaces DKP's
  /// direct feedback. CPU only; incompatible with muPC scaling, residual connections, ePC and
  /// cross-entropy. Must be set before Compile(). OFF by default.
  /// @param inputActivation Activation of the top-down prediction of the input layer (tanh for
  /// data in [-1, 1], linear for unbounded data). Deeper edges reuse the bottom-up activation.
  void SetUseBidirectional(bool enabled, AccumT alphaGen = AccumT(0.01),
                           AccumT alphaDisc = AccumT(1),
                           ActivationType inputActivation = ActivationType::TANH)
  {
    useBidirectional = enabled;
    bpcAlphaGen = alphaGen;
    bpcAlphaDisc = alphaDisc;
    bpcInputActivation = inputActivation;
  }

  /// @brief Randomizes the weights (W and Psi) of each layer.
  void RandomizeWeights(std::mt19937& rng, const char* distribution = "normal")
  {
    ValidateDistribution(distribution);
    for (auto& l : layers)
      l->RandomizeWeights(rng, distribution);
  }

  /// @brief Resets each layer's state without touching learned weights.
  void ResetState() noexcept
  {
    for (auto& l : layers)
      l->ResetState();
  }

  /// @brief Prepares for a new batch. Clamping and ProjectForward() overwrite every belief before
  /// it is read, so only momentum needs zeroing; ePC also reads the previous errors, so it gets
  /// the full ResetState(). With no settling steps nothing recomputes the hidden errors, so that
  /// case resets them too.
  void BeginBatch(int inferenceSteps) noexcept
  {
    const bool fullReset = useEPC || inferenceSteps < 1;
    for (auto& l : layers)
      fullReset ? l->ResetState() : l->ResetMomentum();
  }

  /// @brief Clamps the input to the first layer.
  void Clamp(const std::vector<T>& input)
  {
    layers.front()->ClampState(input);
  }

  /// @brief Seeds hidden layers from a genuine forward pass through
  /// current weights, instead of zero-init. Call after Clamp(), before
  /// the settling loop.
  void ProjectForward() noexcept
  {
    // A clamped layer above (the training target) is kept; Predict leaves the terminal free, so it
    // receives mu. Hidden errors stay zero from BeginBatch(), exact because z == mu after this.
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

  /// @brief Runs the DFA phase on every non-terminal layer. Call after
  /// the settle loop, so its injection uses the converged terminal
  /// error.
  void DirectFeedbackUpdate() noexcept
  {
    // Nothing to do (and no refresh to pay for) when feedback is off on every layer.
    if (useBidirectional ||
        std::all_of(layers.begin(), layers.end() - 1, [](auto& l) { return l->FeedbackOff(); }))
      return;
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->ComputeMuOnly();
    for (size_t i = 0; i < layers.size() - 1; ++i)
      layers[i]->DirectFeedbackUpdate();
  }

  /// @brief Computes the terminal layer's error/energy against its
  /// clamped target.
  AccumT CalculateTerminalError() noexcept
  {
    return GetTerminalLayer()->CalculateState(false);
  }

  /// @brief Runs one settling step on every layer.
  AccumT Step(bool needEnergy = true) noexcept
  {
    AccumT e(0);
    for (auto& l : layers)
      e += l->CalculateState(needEnergy);
    for (auto& l : layers)
      l->UpdateState();
    return needEnergy ? e : AccumT(0);
  }

  /// @brief ePC's settling step: a full forward sweep followed by a
  /// full backward sweep chaining the terminal's error down through
  /// every hidden layer.
  void EPCStep() noexcept
  {
    layers[0]->ComputeMuOnly();
    for (size_t i = 1; i + 1 < layers.size(); ++i)
    {
      layers[i]->ReconstructBelief();
      layers[i]->ComputeMuOnly();
    }
    GetTerminalLayer()->CalculateState(false);

    const T* adjointAbove = GetTerminalLayer()->GetErrors();
    bool firstHop = true;
    for (int i = (int)layers.size() - 2; i >= 1; --i)
    {
      layers[i]->ComputeAdjoint(adjointAbove, firstHop ? AccumT(-1) : AccumT(1));
      firstHop = false;
      layers[i]->UpdateErrorEPC();
      adjointAbove = layers[i]->GetAdjoint();
    }
  }

  /// @brief Applies weight updates to every layer.
  /// @brief Re-centers every non-terminal layer's W rows after each UpdateWeights().
  /// Off by default.
  void SetCenterWeights(bool enabled) noexcept
  {
    if (enabled == centerWeights)
      return;
    centerWeights = enabled;
    graphCaptured = false;
  }

  void UpdateWeights() noexcept
  {
    // bPC's weight gradients need the errors at the settled state, not the last step's start.
    if (useBidirectional)
      for (auto& l : layers)
        l->CalculateState(false);
    // Refreshes preact against the current z before computing gradients. The errors e are
    // deliberately NOT refreshed (last settling step's; tested: no gain from 5 steps up, worse at 1).
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->ComputeMuOnly();
    for (size_t i = 0; i + 1 < layers.size(); i++)
      layers[i]->UpdateWeights();
    if (centerWeights)
      for (size_t i = 0; i + 1 < layers.size(); ++i)
        layers[i]->CenterWeights();
  }

  /// @throws std::logic_error if Adam/AdamW is requested after an SGD Compile().
  void SetOptimizer(OptimizerType o)
  {
    for (auto& layer : layers)
      layer->SetOptimizer(o);
  }
  /// @throws std::logic_error if Adam/AdamW is requested after an SGD Compile().
  void SetPsiOptimizer(OptimizerType o)
  {
    for (auto& layer : layers)
      layer->SetPsiOptimizer(o);
  }
  void SetLearningRate(AccumT lr) noexcept
  {
    for (auto& layer : layers)
      layer->SetLearningRate(lr);
  }
  void SetFeedbackRate(AccumT fl) noexcept
  {
    for (auto& layer : layers)
      layer->SetFeedbackRate(fl);
  }

  FullPCLayerT<T, AccumT>* GetTerminalLayer() noexcept
  {
    return layers.back().get();
  }
  std::vector<std::unique_ptr<FullPCLayerT<T, AccumT>>>& GetLayers() noexcept
  {
    return layers;
  }
  const std::vector<std::unique_ptr<FullPCLayerT<T, AccumT>>>& GetLayers() const noexcept
  {
    return layers;
  }
  int GetBatchSize() const noexcept
  {
    return batchSize;
  }
  DeviceType GetDevice() const noexcept
  {
    return device;
  }

  /// @brief Full train step: reset, clamp input+target, run all four
  /// DKP-PC phases in order, unclamp.
  /// @param x Flattened input batch, clamped to the input layer.
  /// @param y Flattened target batch, clamped to the terminal layer.
  /// @param inferenceSteps Number of settling steps for phase 2.
  /// @return The final settling step's total energy, before weight updates.
  AccumT TrainStep(const std::vector<T>& x, const std::vector<T>& y, int inferenceSteps = 1)
  {
    DenormalGuard denormals;
    DynamicThread(batchSize);
    BeginBatch(inferenceSteps);
    Clamp(x);
    GetTerminalLayer()->ClampState(y);

    auto settleStep = [this]()
    {
      if (useEPC)
        EPCStep();
      else
        Step(false);
      if (useIPC)
      {
        UpdateWeights();
        for (auto& l : layers)
          l->InvalidateMuCache();
      }
    };

    auto trainPass = [&]()
    {
      ProjectForward();
      CalculateTerminalError();
      for (int t = 0; t < inferenceSteps; t++)
        settleStep();
      DirectFeedbackUpdate();
      if (!useIPC)
        UpdateWeights();
    };

    if (device == DeviceType::DEVICE_GPU)
    {
      if (!graphCaptured || capturedInferenceSteps != inferenceSteps)
      {
        backend->BeginGraphCapture();
        trainPass();
        bool captureOk = backend->EndGraphCapture();

        if (captureOk)
        {
          graphCaptured = true;
          capturedInferenceSteps = inferenceSteps;

          // Clears every layer's mu-cache after this recording pass, so
          // the fresh CalculateState() read below doesn't reuse stale mu.
          for (auto& l : layers)
            l->InvalidateMuCache();
        }
        else
          std::cerr << "Graph capture failed, falling back to non-graph execution for this "
                       "call.\n";
      }

      if (graphCaptured)
      {
        backend->ReplayGraph();
        // cudaGraphLaunch() only enqueues the replay.
        backend->Synchronize();
      }
      else
      {
        trainPass();
      }
    }
    else
    {
      trainPass();
    }

    AccumT finalEnergy(0);
    for (auto& l : layers)
      finalEnergy += l->CalculateState(true);

    GetTerminalLayer()->UnclampState();
    return finalEnergy;
  }

  /// @brief Forward prediction: clamp input, no target clamped, read the terminal's beliefs.
  /// The forward projection leaves every error at zero, so settling changes nothing and is
  /// skipped, except with bPC, whose generative term leaves nonzero errors.
  std::vector<T> Predict(const std::vector<T>& x, int inferenceSteps)
  {
    DenormalGuard denormals;
    DynamicThread(batchSize);
    BeginBatch(inferenceSteps);
    Clamp(x);
    if (!useBidirectional)
      inferenceSteps = 0;

    auto settleStep = [this]()
    {
      if (useEPC)
        EPCStep();
      else
        Step(false);
    };

    FullPCLayerT<T, AccumT>* terminal = GetTerminalLayer();

    auto settleAndProject = [&]()
    {
      ProjectForward();
      for (int t = 0; t < inferenceSteps; t++)
        settleStep();
      if (inferenceSteps > 0)
        ReadOutLogits(layers, terminal, *backend);
    };

    if (device == DeviceType::DEVICE_GPU)
    {
      if (!predictGraphCaptured || capturedPredictInferenceSteps != inferenceSteps)
      {
        backend->BeginGraphCapture(kPredictGraphSlot);
        settleAndProject();
        bool captureOk = backend->EndGraphCapture(kPredictGraphSlot);

        if (captureOk)
        {
          predictGraphCaptured = true;
          capturedPredictInferenceSteps = inferenceSteps;
        }
        else
          std::cerr << "Predict() graph capture failed, falling back to non-graph execution "
                       "for this call.\n";
      }

      if (predictGraphCaptured)
      {
        backend->ReplayGraph(kPredictGraphSlot);
        // cudaGraphLaunch() only enqueues the replay.
        backend->Synchronize();
      }
      else
        settleAndProject();
    }
    else
    {
      settleAndProject();
    }

    const T* beliefs = terminal->GetBeliefs();
    size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

    std::vector<T> result(count);
    backend->CopyToHost(result.data(), beliefs, count);
    return result;
  }

  /// @brief bPC generation: clamps the terminal layer to `y`, leaves the input layer free,
  /// starts from a top-down sweep and settles, then returns the input layer's beliefs.
  /// @throws std::logic_error if bPC is off.
  std::vector<T> Generate(const std::vector<T>& y, int inferenceSteps)
  {
    DenormalGuard denormals;
    DynamicThread(batchSize);
    if (!useBidirectional)
      throw std::logic_error("FullPCNetworkT::Generate(): needs SetUseBidirectional(true) before Compile().");

    ResetState();
    layers.front()->UnclampState();
    GetTerminalLayer()->ClampState(y);

    for (size_t i = layers.size() - 1; i-- > 0;)
    {
      layers[i]->ComputeDownMu();
      backend->Copy(layers[i]->GetBeliefs(), layers[i]->GetDownMu(),
                    layers[i]->GetBatchSize() * layers[i]->GetInputSize());
    }
    for (int t = 0; t < inferenceSteps; t++)
      Step(false);
    GetTerminalLayer()->UnclampState();

    FullPCLayerT<T, AccumT>* input = layers.front().get();
    const size_t count = input->GetBatchSize() * input->GetInputSize();
    std::vector<T> result(count);
    backend->CopyToHost(result.data(), input->GetBeliefs(), count);
    return result;
  }

  /// @brief Loads all layers into one contiguous block of memory and
  /// wires layerAbove/layerBelow/terminalLayer across every layer. If
  /// useMuPCScaling, computes and applies each layer's `a` and enables
  /// unit-variance init. If useResidualConnections, applies
  /// SetResidual(true) to every middle hidden layer after checking
  /// width match (throws std::invalid_argument on mismatch).
  void Compile()
  {
    if (!layers.empty() && layers.back()->GetInputSize() != layers.back()->GetTerminalSize())
    {
      throw std::invalid_argument(
          "FullPCNetworkT::Compile(): terminalSize (" +
          std::to_string(layers.back()->GetTerminalSize()) +
          ") passed to AddLayer() doesn't match the actual terminal layer's size (" +
          std::to_string(layers.back()->GetInputSize()) + ").");
    }

    // Checked before any memory is allocated, so a throw leaves the network uncompiled.
    if (useResidualConnections)
    {
      for (int l = 2; l <= (int)layers.size() - 2; ++l)
      {
        const FullPCLayerT<T, AccumT>* layer = layers[l - 1].get();
        if (layer->GetInputSize() != layer->GetOutputSize())
        {
          throw std::invalid_argument(
              "FullPCNetworkT::Compile(): residual connections require "
              "matching width, layer index " +
              std::to_string(l - 1) + " has input size " + std::to_string(layer->GetInputSize()) +
              " but output size " + std::to_string(layer->GetOutputSize()) + ".");
        }
      }
    }

    if (useBidirectional)
    {
      if (device != DeviceType::DEVICE_CPU)
        throw std::invalid_argument("FullPCNetworkT::Compile(): bidirectional PC is CPU only.");
      if (useMuPCScaling || useResidualConnections || useEPC || GetTerminalLayer()->GetCrossEntropy())
        throw std::invalid_argument("FullPCNetworkT::Compile(): bidirectional PC cannot combine with "
                                    "muPC scaling, residual connections, ePC or cross-entropy.");
      // Edge i predicts layer i's state: the input layer gets its own activation, deeper layers
      // reuse the activation of the bottom-up edge that predicts them.
      for (size_t i = 0; i < layers.size(); ++i)
        layers[i]->SetBidirectional(true, bpcAlphaGen, bpcAlphaDisc,
                                    i == 0 ? bpcInputActivation : layers[i - 1]->GetActivation());
    }

    FlushDenormalsOnWorkers();
    size_t total_elements_needed = 0;
    for (auto& layer : layers)
    {
      layer->TrimToActiveFeatures();
      total_elements_needed += layer->GetRequiredElements();
    }

    if (device == DeviceType::DEVICE_CPU)
    {
      cpuArena = std::make_unique<MemoryArenaT<T>>(total_elements_needed, false);
      for (auto& layer : layers)
      {
        layer->BindMemory(*cpuArena);
        layer->SetTerminalLayer(layers.back().get());
      }
    }
#if defined(DEEPITY_USE_CUDA)
    else
    {
      backend->PrepareForBatchSize(batchSize);
      gpuArena = std::make_unique<DeviceMemoryArenaT<T, AccumT>>(backend.get(),
                                                                 total_elements_needed);
      for (auto& layer : layers)
      {
        layer->BindMemory(*gpuArena);
        layer->SetTerminalLayer(layers.back().get());
      }
    }
#endif

    if (!useMuPCScaling && !useResidualConnections)
      return;

    const int L = (int)layers.size() - 1;
    const int H = L - 1;

    if (L < 1)
      return;

    if (useMuPCScaling)
    {
      const AccumT d_in = AccumT(layers[0]->GetInputSize());

      AccumT N;
      if (H > 0)
      {
        N = AccumT(0);
        for (int i = 0; i < L - 1; ++i)
          N = (std::max)(N, AccumT(layers[i]->GetOutputSize()));
      }
      else
      {
        N = AccumT(layers[L - 1]->GetOutputSize());
      }

      for (int l = 1; l <= L; ++l)
      {
        AccumT a;
        if (l == 1)
          a = std::pow(d_in, AccumT(-0.5));
        else if (l == L)
          a = AccumT(1) / N;
        else
          a = std::pow(N * AccumT(L), AccumT(-0.5));

        layers[l - 1]->SetMuPCScale(a);
        layers[l - 1]->SetMuPCInit(true);
      }
    }

    if (useResidualConnections)
    {
      for (int l = 2; l <= H; ++l)
      {
        layers[l - 1]->SetResidual(true);
      }
    }
  }

  void SetUseIPC(bool enabled)
  {
    if (enabled && feedbackThroughOptimizer)
      throw std::invalid_argument("FullPCNetworkT::SetUseIPC(): not compatible with feedback_through_optimizer.");
    useIPC = enabled;
    InvalidateCapturedGraphs();
  }

  /// @brief Experimental. Trains the hidden layers' W and b from the direct-feedback error through the
  /// configured optimizer at the learning rate, instead of a plain SGD step at the feedback rate (which
  /// then drives Psi only). Off by default. CPU only, and not combinable with iPC.
  void SetFeedbackThroughOptimizer(bool enabled)
  {
    if (enabled && useIPC)
      throw std::invalid_argument("FullPCNetworkT::SetFeedbackThroughOptimizer(): not compatible with iPC.");
    if (enabled && device != DeviceType::DEVICE_CPU)
      throw std::invalid_argument("FullPCNetworkT::SetFeedbackThroughOptimizer(): CPU only for now.");
    for (auto& layer : layers)
      layer->SetFeedbackThroughOptimizer(enabled);
    feedbackThroughOptimizer = enabled;
    graphCaptured = false;
  }
  /// @brief Returns whether the direct-feedback error trains W and b through the optimizer.
  bool GetFeedbackThroughOptimizer() const noexcept
  {
    return feedbackThroughOptimizer;
  }

  /// @throws std::logic_error if enabled after a Compile() that had it off.
  void SetUseMomentum(bool enabled, AccumT beta = AccumT(0.9))
  {
    for (auto& layer : layers)
      layer->SetMomentum(enabled, beta);
    InvalidateCapturedGraphs();
  }

  void SetUseCrossEntropy(bool enabled)
  {
    if (enabled && useBidirectional)
      throw std::invalid_argument("FullPCNetworkT: cross-entropy cannot combine with bidirectional PC.");
    GetTerminalLayer()->SetCrossEntropy(enabled);
    InvalidateCapturedGraphs();
  }

  void SetUseEPC(bool enabled)
  {
    if (enabled && useBidirectional)
      throw std::invalid_argument("FullPCNetworkT: ePC cannot combine with bidirectional PC.");
    for (size_t i = 1; i + 1 < layers.size(); ++i)
      layers[i]->SetUseEPC(enabled); // throws first if ePC was trimmed away at Compile()
    useEPC = enabled;
    InvalidateCapturedGraphs();
  }

public:
  /// @brief Forces TrainStep()/Predict() to recapture their CUDA graphs
  /// on their next call. No-op on CPU.
  void InvalidateCapturedGraphs() noexcept
  {
    graphCaptured = false;
    predictGraphCaptured = false;
  }

private:
  std::vector<std::unique_ptr<FullPCLayerT<T, AccumT>>> layers;

  std::unique_ptr<IComputeBackendT<T, AccumT>> backend;
  DeviceType device;

  std::unique_ptr<MemoryArenaT<T>> cpuArena;
#if defined(DEEPITY_USE_CUDA)
  std::unique_ptr<DeviceMemoryArenaT<T, AccumT>> gpuArena;
#endif

  int batchSize;
  bool useIPC = false;
  bool useEPC = false;

  bool useMuPCScaling = false;
  bool useResidualConnections = false;

  bool useBidirectional = false;
  AccumT bpcAlphaGen = AccumT(0.01);
  AccumT bpcAlphaDisc = AccumT(1);
  ActivationType bpcInputActivation = ActivationType::TANH;

  bool centerWeights = false;
  bool feedbackThroughOptimizer = false; ///< See SetFeedbackThroughOptimizer().
  bool graphCaptured = false;
  int capturedInferenceSteps = -1;

  // Predict()'s own graph, kept in a separate slot from TrainStep()'s
  // above since they capture different operations.
  bool predictGraphCaptured = false;
  int capturedPredictInferenceSteps = -1;
  static constexpr size_t kPredictGraphSlot = 1;
};
} // namespace Deep
