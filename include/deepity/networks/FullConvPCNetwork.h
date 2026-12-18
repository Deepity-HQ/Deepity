#pragma once
#include <deepity/backend/Backend.h>
#include <deepity/layers/FullConvPCLayer.h>
#include <deepity/utils/DeviceMemoryArena.h>
#include <deepity/utils/MemoryArena.h>
#include <memory>
#include <random>
#include <vector>

/**
 * @file FullConvPCNetwork.h
 * @brief Convolutional analog of FullPCNetwork -- see FullConvPCLayer.h
 * for the activation-placement convention this class's math follows
 * (conv activates `mu` directly, unlike the dense layer's raw-mu/
 * activated-zF split).
 */

namespace Deep
{
/// @brief Convolutional Predictive Coding network combining every PC
/// variant FullPCNetwork has, adapted for conv layers.
class FullConvPCNetwork
{
public:
  /// @brief Makes the next TrainStep()/Predict() record their CUDA graphs again. Rates, lambda and
  /// the optimizer are baked into captured kernels, so call this after changing any of them.
  /// No-op on CPU.
  void InvalidateCapturedGraphs() noexcept
  {
    graphCaptured = false;
    predictGraphCaptured = false;
  }

  explicit FullConvPCNetwork(int batchSize, DeviceType device = DeviceType::DEVICE_CPU);
  ~FullConvPCNetwork() = default;

  FullConvPCNetwork(const FullConvPCNetwork&) = delete;
  FullConvPCNetwork& operator=(const FullConvPCNetwork&) = delete;

  /// @param outChannels 0 marks a terminal layer.
  /// @param terminalSize the network's final output size (flat channel
  /// count), required on every AddLayer() call, validated against the
  /// actual terminal layer's inChannels at Compile() time.
  void AddLayer(int inChannels, int outChannels, int inHeight, int inWidth, int kernelH,
                int kernelW, int strideH, int strideW, int padH, int padW, int terminalSize,
                float lr, float ir, float fl, float lmbda, ActivationType aType,
                ActivationType dType, int poolH = 1, int poolW = 1, int poolStrideH = 1,
                int poolStrideW = 1);

  void SetUseMuPCScaling(bool enabled) noexcept
  {
    useMuPCScaling = enabled;
  }
  void SetUseResidualConnections(bool enabled) noexcept
  {
    useResidualConnections = enabled;
  }

  /// @param distribution Forwarded to every layer's RandomizeWeights();
  /// see FullConvPCLayer::RandomizeWeights()'s own doc comment.
  void RandomizeWeights(std::mt19937& rng, const char* distribution = "normal");
  void ResetState() noexcept;
  void Clamp(const std::vector<float>& input);
  void ProjectForward() noexcept;
  float CalculateTerminalError() noexcept;
  void DirectFeedbackUpdate() noexcept;
  float Step(bool computeEnergy = true) noexcept;
  /// @brief ePC's settling step: full forward sweep (bottom to top) then
  /// full backward sweep (top to bottom), see FullPCNetwork::EPCStep()
  /// for the identical dense-side structure this mirrors.
  void EPCStep() noexcept;
  void UpdateWeights() noexcept;

  /// @brief Re-centers every non-terminal layer's W rows after each UpdateWeights().
  /// Off by default.
  void SetCenterWeights(bool enabled) noexcept
  {
    if (enabled == centerWeights)
      return;
    centerWeights = enabled;
    graphCaptured = false;
  }

  void SetOptimizer(OptimizerType o) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetOptimizer(o);
  }
  void SetPsiOptimizer(OptimizerType o) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetPsiOptimizer(o);
  }
  void SetLearningRate(float lr) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetLearningRate(lr);
  }
  void SetFeedbackRate(float fl) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetFeedbackRate(fl);
  }
  void SetInferenceRate(float ir) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetInferenceRate(ir);
  }
  void SetAdamEpsilon(float eps) noexcept
  {
    for (auto& layer : layers)
      layer->SetAdamEpsilon(eps);
  }
  /// @brief PCX's own init (uniform +-1/sqrt(fan_in)), in place of
  /// Kaiming-normal. Call before RandomizeWeights(), like SetMuPCInit().
  void SetUsePCXInit(bool enabled) noexcept
  {
    for (auto& layer : layers)
      layer->SetPCXInit(enabled);
  }

  FullConvPCLayer* GetTerminalLayer() noexcept
  {
    return layers.back().get();
  }
  std::vector<std::unique_ptr<FullConvPCLayer>>& GetLayers() noexcept
  {
    return layers;
  }
  const std::vector<std::unique_ptr<FullConvPCLayer>>& GetLayers() const noexcept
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

  /// @brief Saves every layer's weights and Adam moments (see
  /// FullConvPCLayer::GetStateDict()) to `filepath`, as a single
  /// safetensors-format file (see ModelIO.h). Safe under any backend:
  /// syncs device-resident parameters to host first.
  /// @return true. Failures (unwritable path, missing or corrupt file, shape or dtype mismatch) throw with the reason.
  bool Save(const std::string& filepath) const;
  /// @brief The reverse of Save(): loads weights and Adam moments from
  /// `filepath` into this (already-compiled) network, pushing them back
  /// to device memory afterward if this network's backend needs that.
  /// @return true. Failures (unwritable path, missing or corrupt file, shape or dtype mismatch) throw with the reason.
  bool Load(const std::string& filepath);

  /// @brief Runs one training step.
  /// @param computeEnergy If false, skips the per-layer energy readout
  /// and returns the last value that was computed instead.
  float TrainStep(const std::vector<float>& x, const std::vector<float>& y, int inferenceSteps = 1,
                  bool computeEnergy = true);
  std::vector<float> Predict(const std::vector<float>& x, int inferenceSteps);

  /// @brief Each layer's FullConvPCLayer::GetDiagnosticStats(), flat and
  /// row-major [layer][stat] (4 stats/layer: error mean, error RMS,
  /// weight norm, dead-mu fraction). Call right after TrainStep() to see
  /// what the state that just drove a real weight update looked like.
  std::vector<float> GetAllLayerDiagnostics() const;

  void Compile();

  /// @see Salvatori et al., "Incremental Predictive Coding", https://arxiv.org/abs/2212.00720
  void SetUseIPC(bool enabled) noexcept
  {
    useIPC = enabled;
  }
  void SetUseMomentum(bool enabled, float beta = 0.9f) noexcept
  {
    for (auto& layer : layers)
      layer->SetMomentum(enabled, beta);
  }
  void SetUseCrossEntropy(bool enabled) noexcept
  {
    graphCaptured = false;
    predictGraphCaptured = false;
    GetTerminalLayer()->SetCrossEntropy(enabled);
  }
  /// @see Goemaere et al., "ePC: Fast and Deep Predictive Coding in
  /// Digital Simulation", https://arxiv.org/abs/2505.20137
  void SetUseEPC(bool enabled) noexcept
  {
    useEPC = enabled;
    for (size_t i = 1; i + 1 < layers.size(); ++i)
      layers[i]->SetUseEPC(enabled);
  }

private:
  std::vector<std::unique_ptr<FullConvPCLayer>> layers;

  std::unique_ptr<IComputeBackend> backend;
  DeviceType device;

  std::unique_ptr<MemoryArena> cpuArena;
#if defined(DEEPITY_USE_CUDA)
  std::unique_ptr<DeviceMemoryArena> gpuArena;
#endif

  int batchSize;
  bool useIPC = false;
  bool useEPC = false;

  bool useMuPCScaling = false;
  bool useResidualConnections = false;

  bool centerWeights = false;
  bool graphCaptured = false;
  int capturedInferenceSteps = -1;

  /// @brief Predict()'s own graph slot, separate from TrainStep()'s
  /// (different op sequence, no UpdateWeights()).
  static constexpr size_t kPredictGraphSlot = 1;
  bool predictGraphCaptured = false;
  int capturedPredictInferenceSteps = -1;

  /// @brief Last energy TrainStep() actually computed; returned as-is
  /// when a call skips the readout via computeEnergy=false.
  float lastEnergy = 0.0f;
};
} // namespace Deep
