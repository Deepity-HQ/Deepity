#pragma once
#include <deepity/backend/Backend.h>
#include <deepity/layers/SimplePCLayer.h>
#include <deepity/utils/DeviceMemoryArena.h>
#include <deepity/utils/MemoryArena.h>
#include <memory>
#include <random>
#include <vector>

/**
 * @file SimplePCNetwork.h
 * @brief Network wrapper for SimplePCLayer, mirroring DiscriminativePCNetwork
 * (minus precision/UpdatePrecision()).
 *
 * @code{.cpp}
 * #include <deepity/networks/SimplePCNetwork.h>
 *
 * Deep::SimplePCNetwork network(1);
 * network.addLayer({...});
 * network.Clamp(input);
 * network.CalculateState();
 * @endcode
 *
 * The network owns a single IComputeBackend (CPU by default, GPU if
 * requested at construction) and passes it down into every layer it
 * creates.
 * @version 1.1
 * @date 2026-09-05
 * @author Jack Rose
 */

namespace Deep
{
/// @brief An abstracted class for an array of `SimplePCLayer`
class SimplePCNetwork
{
public:
  /// @brief Makes the next TrainStep()/Predict() record their CUDA graphs again. Rates, lambda and
  /// the optimizer are baked into captured kernels, so call this after changing any of them.
  /// No-op on CPU.
  void InvalidateCapturedGraphs() noexcept
  {
    graphCaptured = false;
    predictGraphCaptured = false;
    plainPredictGraphCaptured = false;
  }

  /// @brief Constructs an empty network with a predetermined batch size.
  /// @param batchSize Batch size
  /// @param device Which device this network's layers should run
  ///        on. Defaults to DEVICE_CPU, preserving existing
  ///        behavior exactly for anyone not explicitly requesting
  ///        DEVICE_GPU.
  explicit SimplePCNetwork(int batchSize, DeviceType device = DeviceType::DEVICE_CPU);

  SimplePCNetwork(const SimplePCNetwork&) = delete;
  SimplePCNetwork& operator=(const SimplePCNetwork&) = delete;

  ~SimplePCNetwork() = default;

  /// @brief Adds a layer to the network.
  /// @param size input size
  /// @param nextSize output size
  /// @param lr learning rate for beliefs
  /// @param ir learning rate for weights
  /// @param lmbda weight decay (L2 regularization) coefficient
  /// @param act activation function
  /// @param dAct derivative of previous activation function
  void AddLayer(int size, int nextSize, float lr, float ir, float lmbda,
                void (*act)(float*, size_t), void (*dAct)(float*, size_t, bool));

  /// @brief Same as the function-pointer overload above, taking an
  /// ActivationType pair instead, the enum-based dispatch used by
  /// callers (e.g. the Python bindings) that name an activation by
  /// type rather than linking against its concrete function.
  /// @param size input size
  /// @param nextSize output size
  /// @param lr learning rate for beliefs
  /// @param ir learning rate for weights
  /// @param lmbda weight decay (L2 regularization) coefficient
  /// @param aType activation type
  /// @param dType activation derivative type
  void AddLayer(int size, int nextSize, float lr, float ir, float lmbda, ActivationType aType,
                ActivationType dType);

  /// @brief Randomizes the weights of each layer
  /// @param rng The classic Mersenne Twister
  /// @param distribution A string representation of (normal, uniform) distribution. For
  /// example: "normal(0, 1)" for a standard normal. The default "normal" has no "(a,b)"
  /// and so deliberately fails to parse, falling back to each layer's own existing default.
  void RandomizeWeights(std::mt19937& rng, const char* distribution = "normal");

  /// @brief Resets each layer's state without touching learned weights.
  void ResetState() noexcept;

  /// @brief Clamps the input to the first layer, necessary for prediction
  /// @param input reference to input vector
  void Clamp(const std::vector<float>& input);

  /// @brief Calculates the state of each layer
  /// @param needEnergy ask for energy after
  /// @return Returns total energy if asked for
  float CalculateState(bool needEnergy = true);

  /// @brief Updates each layer's state
  void UpdateState();

  /// @brief Updates each layer's weights
  void UpdateWeights();

  /// @brief Re-centers every non-terminal layer's W rows after each UpdateWeights().
  /// Off by default.
  void SetCenterWeights(bool enabled) noexcept
  {
    if (enabled == centerWeights)
      return;
    centerWeights = enabled;
    graphCaptured = false;
  }

  // NOTE: no UpdatePrecision(), precision doesn't exist in this class.

  /// @brief Uses softmax cross-entropy error on the terminal layer only: its error becomes
  /// z - softmax(mu below) instead of z - mu. Off by default. The energy then is a log-loss, not
  /// comparable with the squared-error energy.
  void SetUseCrossEntropy(bool enabled) noexcept
  {
    graphCaptured = false;
    predictGraphCaptured = false;
    plainPredictGraphCaptured = false;
    GetTerminalLayer()->SetCrossEntropy(enabled);
  }

  /// @brief Returns the network's terminal (final) layer.
  /// @return Pointer to the last layer added via AddLayer().
  SimplePCLayer* GetTerminalLayer() noexcept
  {
    return layers.back().get();
  }

  /// @brief Returns every layer in the network, in the order they were added.
  /// @return A reference to the internal layer list.
  std::vector<std::unique_ptr<SimplePCLayer>>& GetLayers() noexcept
  {
    return layers;
  }

  /// @brief Returns every layer in the network, in the order they were added.
  /// @return A const reference to the internal layer list.
  const std::vector<std::unique_ptr<SimplePCLayer>>& GetLayers() const noexcept
  {
    return layers;
  }

  /// @brief Returns the batch size for the network's layers
  /// @return size_t batchSize
  int GetBatchSize() const noexcept
  {
    return batchSize;
  }

  /// @brief Returns which device this network's layers run on.
  DeviceType GetDevice() const noexcept
  {
    return device;
  }

  /// @brief Sets the optimizer used for weight updates on every layer.
  /// @param o The optimizer type to apply.
  void SetOptimizer(OptimizerType o) noexcept
  {
    InvalidateCapturedGraphs();
    for (auto& layer : layers)
      layer->SetOptimizer(o);
  }

  /// @brief Runs a complete training step (clamp, settle, update, unclamp)
  /// @param x The batched input data
  /// @param y The batched target data
  /// @param inferenceSteps The number of relaxation iterations
  /// @return The energy of the last settling step (0 if inferenceSteps is 0), before weight updates
  float TrainStep(const std::vector<float>& x, const std::vector<float>& y, int inferenceSteps);

  /// @brief Runs a forward prediction pass (clamp, settle, read)
  /// @param x The batched input data
  /// @param inferenceSteps The number of relaxation iterations
  /// @return A vector containing the batched predictions
  std::vector<float> Predict(const std::vector<float>& x, int inferenceSteps);

  /// @brief Runs a single, non-iterative forward pass through current
  /// weights, seeding each hidden layer's z from the previous layer's
  /// mu, instead of zero-init. Assumes the input layer (layers[0]) is
  /// already clamped before this is called.
  /// @warning Layer 0's error (e) and this call's energy return value
  /// are meaningless here; only mu is used.
  void ProjectForward() noexcept;

  /// @brief Full train step with forward-projection initialization,
  /// all in one call: reset, clamp, project, settle, update weights,
  /// unclamp. Matches TrainStep()'s signature/return convention, with
  /// ProjectForward() inserted between clamping the input and the
  /// target.
  float TrainStepWithProjection(const std::vector<float>& x, const std::vector<float>& y,
                                int inferenceSteps, bool computeEnergy = true);

  /// @brief Inference-only counterpart to TrainStepWithProjection():
  /// reset, clamp input, project forward, settle, read out the
  /// terminal layer's beliefs. No target clamp, no weight update.
  /// @param x Flattened input batch.
  /// @param inferenceSteps Number of settling steps.
  /// @return The terminal layer's beliefs after settling.
  std::vector<float> PredictWithProjection(const std::vector<float>& x, int inferenceSteps);
  /// @brief Sets mu-cache threshold on every layer, see
  /// SimplePCLayer::SetMuCacheThreshold() for semantics. Safe to call any
  /// time after Compile().
  void SetMuCacheThreshold(float threshold) noexcept;

  /// @brief Loads all layers into one contiguous block of memory
  /// (MemoryArena for DEVICE_CPU, DeviceMemoryArena for DEVICE_GPU).
  void Compile();

private:
  std::vector<std::unique_ptr<SimplePCLayer>> layers;

  /// @brief The network's own compute backend, created once at
  /// construction and shared by every layer added afterward.
  std::unique_ptr<IComputeBackend> backend;
  /// @brief Which device `backend` actually is, kept alongside
  /// it since IComputeBackend itself doesn't expose its own type,
  /// and Compile() needs to know which arena type to construct.
  DeviceType device;

  bool centerWeights = false;
  bool graphCaptured = false;
  int capturedInferenceSteps = -1;

  /// @brief PredictWithProjection()'s own graph slot, separate from
  /// TrainStepWithProjection()'s (slot 0).
  static constexpr size_t kPredictGraphSlot = 1;
  bool predictGraphCaptured = false;
  int capturedPredictInferenceSteps = -1;

  /// @brief Predict()'s own graph slot (no forward-projection init).
  static constexpr size_t kPlainPredictGraphSlot = 2;
  bool plainPredictGraphCaptured = false;
  int capturedPlainPredictInferenceSteps = -1;

  /// @brief Used when device == DEVICE_CPU.
  std::unique_ptr<MemoryArena> cpuArena;
  /// @brief Used when device == DEVICE_GPU.
#if defined(DEEPITY_USE_CUDA)
  std::unique_ptr<DeviceMemoryArena> gpuArena;
#endif

  int batchSize;
};
} // namespace Deep