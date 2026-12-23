#pragma once

#include <deepity/backend/IComputeBackend.h>
#include <deepity/layers/Layer.h>
#include <deepity/utils/Activations.h>
#include <deepity/utils/AdamOptimizer.h>
#include <deepity/utils/DeviceMemoryArena.h>
#include <deepity/utils/MemoryArena.h>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

/**
 * @file FullPCLayerT.h
 * @brief Templated counterpart to FullPCLayer, over a storage type `T`
 * (the layer's own beliefs/errors/weights/activations) and an
 * accumulator type `AccumT` (the Adam/AdamW optimizer's gradient/
 * moment state).
 *
 * Does not inherit from Layer, so a FullPCLayerT<T> cannot be used
 * polymorphically as a Layer*. Every other layer (SimplePCLayer,
 * DirectKPPCLayer, GaussSeidelPCLayer, the conv family) still derives
 * from Layer as usual.
 */

namespace Deep
{
/// @brief Templated counterpart to FullPCLayer.
template <typename T, typename AccumT = T>
class FullPCLayerT
{
protected:
  size_t size;         ///< This layer's own belief (z) size.
  size_t nextSize;     ///< Size of the layer above (0 marks a terminal layer).
  size_t terminalSize; ///< Size of the network's final output layer.
  size_t batchSize;    ///< Batch size.

  AccumT lr;    ///< Learning rate for W.
  AccumT ir;    ///< Inference rate (Euler integration step size).
  AccumT fl;    ///< Feedback rate for Psi.
  AccumT lmbda; ///< Weight decay (L2 regularization) coefficient, shared between W and Psi.

  AccumT a = AccumT(1); ///< muPC forward-scaling factor, see SetMuPCScale().
  bool useResidual = false; ///< Whether the residual/skip connection is enabled, see SetResidual().

  bool useMuPCInit = false; ///< Whether unit-variance W init is enabled, see SetMuPCInit().

  bool isClamped = false;    ///< Whether ClampState() is currently active.
  bool muCacheValid = false; ///< Whether `cachedMu` holds a valid, up-to-date value.
  bool trimmed = false; ///< Set at Compile(): buffers only a disabled feature uses are not allocated.

  // What BindMemory() and GetRequiredElements() allocate. A standalone layer (trimmed == false) keeps everything.
  bool NeedsMuCache() const noexcept { return !trimmed || layerBelow == nullptr; } // only the input layer is clamped
  bool NeedsMomentum() const noexcept { return !trimmed || useMomentum; }
  bool NeedsAdjoint() const noexcept { return !trimmed || useEPC; }
  bool NeedsAdam(OptimizerType o) const noexcept { return !trimmed || o != OptimizerType::SGD; }
  bool muFresh = false;      ///< mu/preact were just computed from the current z and weights; the next CalculateState() skips recomputing them.

  FullPCLayerT* layerAbove = nullptr; ///< The next layer up, or nullptr if this is terminal.
  FullPCLayerT* layerBelow =
      nullptr; ///< The next layer down, or nullptr if this is the input layer.
  FullPCLayerT* terminalLayer =
      nullptr; ///< The network's terminal layer, for DirectFeedbackUpdate().

  ActivationType activationType; ///< This layer's activation type.

  OptimizerType opt = OptimizerType::SGD;    ///< Optimizer for W/b.
  OptimizerType optPsi = OptimizerType::SGD; ///< Optimizer for Psi.

  /// @brief Custom deleter type for `backend`, needed since
  /// IComputeBackendT<T, AccumT> is an abstract base, see the member below.
  using BackendDeleter = void (*)(IComputeBackendT<T, AccumT>*);
  std::unique_ptr<IComputeBackendT<T, AccumT>, BackendDeleter> backend; ///< This layer's compute backend.

  T* z = nullptr; ///< This layer's belief buffer, shape [batchSize, size].
  T* e = nullptr; ///< This layer's error buffer, shape [batchSize, size].

  T* W = nullptr;        ///< Weight matrix, shape [nextSize, size].
  T* b = nullptr;        ///< Bias vector, length nextSize.
  T* mu = nullptr;       ///< Forward prediction buffer, shape [batchSize, nextSize].
  T* cachedMu = nullptr; ///< Cached mu, valid when muCacheValid is true.
  T* preact = nullptr;   ///< Pre-activation snapshot of mu, see FullPCLayer's own doc comment.
  T* cachedPreact = nullptr; ///< Cached pre-activation, valid alongside cachedMu.
  /// @brief nextSize-shaped scratch holding f'(preact), kept at AccumT
  /// precision (not T) since the raw derivative can underflow to zero
  /// at low-precision T.
  std::vector<AccumT> derivScratch;
  std::vector<AccumT> feedbackError; ///< nextSize-shaped scratch, see FullPCLayer's own doc comment, kept at AccumT precision.
  T* Psi = nullptr;  ///< Direct feedback (DFA) weight matrix, shape [size, terminalSize].
  std::vector<AccumT> proj; ///< Scratch buffer for DirectFeedbackUpdate()'s W update.
  bool feedbackThroughOptimizer = false; ///< The DFA step trains W and b through the optimizer, see SetFeedbackThroughOptimizer().
  bool dfaPending = false;               ///< proj holds a DFA error for UpdateWeights() to fold into its own.

  std::vector<AccumT> grad_W; ///< W's gradient scratch buffer.
  std::vector<AccumT> grad_b; ///< b's gradient scratch buffer.
  std::vector<AccumT> m_W;    ///< Adam/AdamW first-moment buffer for W.
  std::vector<AccumT> v_W;    ///< Adam/AdamW second-moment buffer for W.
  std::vector<AccumT> m_b;    ///< Adam/AdamW first-moment buffer for b.
  std::vector<AccumT> v_b;    ///< Adam/AdamW second-moment buffer for b.

  std::vector<AccumT> grad_Psi; ///< Psi's gradient scratch buffer.
  std::vector<AccumT> m_Psi;    ///< Adam/AdamW first-moment buffer for Psi.
  std::vector<AccumT> v_Psi;    ///< Adam/AdamW second-moment buffer for Psi.

  int t_device = 0;        ///< Adam/AdamW step count for W/b.
  AccumT lr_device = AccumT(0); ///< Mirror of `lr`, passed by address to the backend.
  int tPsi_device = 0;      ///< Adam/AdamW step count for Psi.
  AccumT fl_device = AccumT(0); ///< Mirror of `fl`, passed by address to the backend.

  std::vector<AccumT> feedbackScratch; ///< Scratch buffer for the feedback GEMM's output.

  T* v = nullptr;        ///< Momentum buffer for the settling update, see SetMomentum().
  bool useMomentum = false;  ///< Whether momentum settling is enabled, see SetMomentum().
  AccumT momentumBeta = AccumT(0.9); ///< Momentum EMA decay rate, see SetMomentum().

  bool useCrossEntropy = false; ///< Whether softmax cross-entropy energy is enabled.
  /// @brief Per-row energy scratch for the cross-entropy path. Unused
  /// on CPU, kept for CUDA-path parity.
  std::vector<AccumT> rowEnergies;

  bool useEPC = false;  ///< Whether ePC settling is enabled, see SetUseEPC().
  T* adjoint = nullptr; ///< Chained backward-sweep signal, shape [batchSize, size].

  std::unique_ptr<MemoryArenaT<T>>
      localArena; ///< This layer's own arena, used when it isn't bound into a network-wide one.

  /// @name Bidirectional PC (bPC), see SetBidirectional()
  /// Everything below stays null/empty unless bPC is on, so a plain layer pays nothing for it.
  ///@{
  bool useBidirectional = false;
  AccumT alphaGen = AccumT(1);  ///< Weight on the top-down errors.
  AccumT alphaDisc = AccumT(1); ///< Weight on the bottom-up errors (scales `e`).
  ActivationType downActivation = ActivationType::LINEAR; ///< Activation of the top-down prediction.
  T* Wd = nullptr;         ///< Top-down weights, shape [size, nextSize].
  T* bd = nullptr;         ///< Top-down bias, length size.
  T* muDown = nullptr;     ///< Top-down prediction of this layer's z, shape [batchSize, size].
  T* preactDown = nullptr; ///< Pre-activation of muDown.
  T* eDown = nullptr;      ///< alphaGen * (z - muDown), shape [batchSize, size].
  std::vector<AccumT> derivScratchDown; ///< f'(preactDown).
  std::vector<AccumT> downDelta;        ///< f'(preactDown) * eDown, shape [batchSize, size].
  std::vector<AccumT> grad_Wd, m_Wd, v_Wd, grad_bd, m_bd, v_bd;
  mutable std::vector<T> hostWd, hostBd;
  ///@}

  /// @brief Weight update for Wd/bd, called from UpdateWeights() when bPC is on.
  void UpdateDownWeights() noexcept;

  /// @name GetStateDict() host staging
  /// Host-side mirrors of W/b/Psi, for SyncStateDictFromDevice()/
  /// SyncStateDictToDevice() to copy into/out of. GetStateDict() always
  /// returns pointers into these buffers, never a live device pointer.
  ///@{
  mutable std::vector<T> hostW, hostB, hostPsi;
  ///@}

  /// @brief Resizes the host staging buffers above to match W/b/Psi's
  /// current shapes. Idempotent, so GetStateDict(),
  /// SyncStateDictFromDevice(), and SyncStateDictToDevice() can all
  /// call it unconditionally.
  void EnsureStateDictStaging() const noexcept;

public:
  /// @param size input size
  /// @param nextSize output size (0 marks a terminal layer)
  /// @param terminalSize the size of the network's final output layer
  /// @param batchSize batch size
  /// @param learningRate learning rate for W
  /// @param inferenceRate inference rate (Euler integration step size)
  /// @param feedback feedback rate for Psi
  /// @param lmbda weight decay (L2 regularization) coefficient
  /// @param aType activation type
  /// @param dType Unused; the derivative type is derived from @p aType
  /// internally. Kept for call-site parity with FullPCLayer.
  /// @param backend Compute backend to run on; defaults to a new
  /// CPUBackendT<T, AccumT> if nullptr.
  FullPCLayerT(size_t size, size_t nextSize, size_t terminalSize, size_t batchSize,
              AccumT learningRate, AccumT inferenceRate, AccumT feedback, AccumT lmbda,
              ActivationType aType, ActivationType dType,
              IComputeBackendT<T, AccumT>* backend = nullptr);

  ~FullPCLayerT() = default;

  template <typename ArenaT> void BindMemory(ArenaT& arena);
  size_t GetRequiredElements() const noexcept;
  void RandomizeWeights(std::mt19937& seedGenerator, const char* distribution = "normal") noexcept;

  std::map<std::string, TensorDescriptorT<T>> GetStateDict() const;
  /// @brief Adam/AdamW moments (AccumT) for a checkpoint, keyed like Layer::GetOptimizerStateDict().
  /// Host memory only: the moments live in host vectors on the CPU backend.
  std::map<std::string, TensorDescriptorT<AccumT>> GetOptimizerStateDict() const;
  /// @brief Adam/AdamW step counters, keyed "step" (W and b) and "psi_step" (Psi).
  std::map<std::string, int*> GetOptimizerCounters() const;
  bool SupportsCheckpoint() const noexcept
  {
    return true;
  }
  /// @brief Copies W/b/Psi into the host staging buffers GetStateDict()
  /// exposes. Call before reading a GetStateDict() pointer.
  void SyncStateDictFromDevice() const;
  /// @brief Copies the host staging buffers (after writing into a
  /// GetStateDict() pointer) back onto the real W/b/Psi.
  void SyncStateDictToDevice();

  void SetLayerAbove(FullPCLayerT* l) noexcept
  {
    layerAbove = l;
  }
  void SetLayerBelow(FullPCLayerT* l) noexcept
  {
    layerBelow = l;
  }
  void SetTerminalLayer(FullPCLayerT* l) noexcept
  {
    terminalLayer = l;
  }

  /// @brief Sets the muPC forward-scaling factor and rescales DKP's
  /// feedback rate to match.
  void SetMuPCScale(AccumT a) noexcept
  {
    this->a = a;
    fl_device = fl * a;
  }
  AccumT GetMuPCScale() const noexcept
  {
    return a;
  }

  void SetMuPCInit(bool enabled) noexcept
  {
    useMuPCInit = enabled;
  }
  bool GetMuPCInit() const noexcept
  {
    return useMuPCInit;
  }

  /// @throws std::invalid_argument if enabling it while size != nextSize, since the skip would
  /// read past the end of z.
  void SetResidual(bool enabled)
  {
    if (enabled && size != nextSize)
      throw std::invalid_argument("FullPCLayerT::SetResidual(): residual needs size == nextSize.");
    useResidual = enabled;
  }
  bool GetResidual() const noexcept
  {
    return useResidual;
  }

  /// @brief Turns on bidirectional PC: this layer also owns top-down weights Wd that predict its
  /// own z from the layer above, adding alphaGen/2 ||z - f(Wd z_above + bd)||^2 to the energy, while
  /// the existing bottom-up error is scaled by alphaDisc. Must be called before BindMemory().
  void SetBidirectional(bool enabled, AccumT alphaGen, AccumT alphaDisc,
                        ActivationType downActivation) noexcept
  {
    useBidirectional = enabled;
    this->alphaGen = alphaGen;
    this->alphaDisc = alphaDisc;
    this->downActivation = downActivation;
  }
  bool GetBidirectional() const noexcept
  {
    return useBidirectional;
  }
  ActivationType GetActivation() const noexcept
  {
    return activationType;
  }

  /// @brief Computes muDown (the top-down prediction of this layer's z) from the layer above.
  void ComputeDownMu() noexcept;
  /// @brief Computes muDown, eDown and downDelta from the current beliefs. Returns the top-down
  /// energy when asked for. No-op unless bPC is on and this layer has a layer above.
  AccumT ComputeDownError(bool needEnergy) noexcept;
  /// @brief dst = beta * dst + downDelta @ Wd, the signal this layer's top-down error sends to the
  /// layer above. dst has shape [batchSize, nextSize].
  void AccumulateDownFeedback(AccumT* dst, AccumT beta) noexcept;
  const T* GetDownMu() const noexcept
  {
    return muDown;
  }
  T* GetDownWeights() noexcept
  {
    return Wd;
  }
  T* GetDownBiases() noexcept
  {
    return bd;
  }

  void SetCrossEntropy(bool enabled) noexcept
  {
    useCrossEntropy = enabled;
  }
  bool GetCrossEntropy() const noexcept
  {
    return useCrossEntropy;
  }

  /// @brief Always computes real energy.
  AccumT CalculateState() noexcept
  {
    return CalculateState(true);
  }
  AccumT CalculateState(bool needEnergy) noexcept;

  void ComputeMuOnly() noexcept;
  void UpdateState() noexcept;
  void UpdateWeights() noexcept;
  /// @brief Subtracts each row's mean from W (see IComputeBackend::CenterRows()).
  void CenterWeights() noexcept
  {
    if (W != nullptr)
      backend->CenterRows(W, nextSize, size);
  }
  void DirectFeedbackUpdate() noexcept;

  void ReconstructBelief() noexcept;
  void ComputeAdjoint(const T* adjointAbove, AccumT adjointAboveScale = AccumT(1)) noexcept;
  void UpdateErrorEPC() noexcept;
  const T* GetAdjoint() const noexcept
  {
    return adjoint;
  }

  void ClampState(const std::vector<T>& inputData) noexcept;
  void UnclampState() noexcept;
  void ResetState() noexcept;
  /// @brief True when direct feedback does nothing and may be skipped: the feedback rate is zero on
  /// the CPU. Not applied on the GPU, where a recorded graph must keep honoring a later rate change.
  bool FeedbackOff() const noexcept
  {
    return fl == AccumT(0) && !feedbackThroughOptimizer && backend->GetDeviceType() == DeviceType::DEVICE_CPU;
  }
  /// @brief Zeroes only the momentum buffer, the one state that would leak between batches.
  void ResetMomentum() noexcept;

  bool IsClamped() const noexcept
  {
    return isClamped;
  }

  void InvalidateMuCache() noexcept
  {
    muCacheValid = false;
    muFresh = false;
  }

  /// @brief Declares that the last ComputeMuOnly() used the current z and weights, so the next
  /// CalculateState() reuses that mu instead of running the GEMM again. Anything that changes z or
  /// the weights clears it.
  void MarkMuFresh() noexcept
  {
    muFresh = true;
  }

  /// @throws std::logic_error if enabled after a Compile() that had it off.
  void SetMomentum(bool enabled, AccumT beta = AccumT(0.9))
  {
    if (enabled && trimmed && nextSize > 0 && v == nullptr)
      throw std::logic_error("FullPCLayerT::SetMomentum(): momentum was off at Compile(), so its buffer was never allocated. Enable it before Compile().");
    useMomentum = enabled;
    momentumBeta = beta;
  }
  bool GetMomentum() const noexcept
  {
    return useMomentum;
  }
  AccumT GetMomentumBeta() const noexcept
  {
    return momentumBeta;
  }

  /// @throws std::logic_error if enabled after a Compile() that had it off.
  void SetUseEPC(bool enabled)
  {
    if (enabled && trimmed && nextSize > 0 && adjoint == nullptr)
      throw std::logic_error("FullPCLayerT::SetUseEPC(): ePC was off at Compile(), so its buffer was never allocated. Enable it before Compile().");
    useEPC = enabled;
  }
  bool GetUseEPC() const noexcept
  {
    return useEPC;
  }

  /// @throws std::logic_error if Adam/AdamW is requested but SGD was compiled (no moment buffers).
  void SetOptimizer(OptimizerType o)
  {
    if (o != OptimizerType::SGD && trimmed && nextSize > 0 && m_W.empty())
      throw std::logic_error("FullPCLayerT::SetOptimizer(): the optimizer was SGD at Compile(), so Adam's buffers were never allocated. Set it before Compile().");
    opt = o;
  }
  /// @throws std::logic_error if Adam/AdamW is requested but SGD was compiled (no moment buffers).
  void SetPsiOptimizer(OptimizerType o)
  {
    if (o != OptimizerType::SGD && trimmed && nextSize > 0 && m_Psi.empty())
      throw std::logic_error("FullPCLayerT::SetPsiOptimizer(): the Psi optimizer was SGD at Compile(), so Adam's buffers were never allocated. Set it before Compile().");
    optPsi = o;
  }
  /// @brief Makes the next BindMemory()/GetRequiredElements() skip buffers whose feature is off. Called by
  /// the network's Compile(); a standalone layer keeps every buffer.
  void TrimToActiveFeatures() noexcept
  {
    trimmed = true;
  }
  void SetLearningRate(AccumT learningRate) noexcept;
  void SetInferenceRate(AccumT inferenceRate) noexcept
  {
    ir = inferenceRate;
  }
  void SetFeedbackRate(AccumT feedbackRate) noexcept;
  void SetLambda(AccumT lmbda) noexcept
  {
    this->lmbda = lmbda;
  }

  T* GetBeliefs() noexcept
  {
    return z;
  }
  const T* GetErrors() const noexcept
  {
    return e;
  }
  const T* GetMu() const noexcept
  {
    return mu;
  }
  const T* GetWeights() const noexcept
  {
    return W;
  }
  T* GetWeights() noexcept
  {
    return W;
  }
  const T* GetDirectFeedbackWeights() const noexcept
  {
    return Psi;
  }
  /// @brief When on, DirectFeedbackUpdate() no longer adds a plain SGD step at the feedback rate to W.
  /// It hands its error to UpdateWeights(), which folds it into the local error, so one optimizer step at
  /// the learning rate trains W and b. The feedback rate then only drives Psi.
  void SetFeedbackThroughOptimizer(bool enabled) noexcept
  {
    feedbackThroughOptimizer = enabled;
    dfaPending = false;
  }
  const T* GetBiases() const noexcept
  {
    return b;
  }
  T* GetBiases() noexcept
  {
    return b;
  }
  IComputeBackendT<T, AccumT>* GetBackend() const noexcept
  {
    return backend.get();
  }

  size_t GetBatchSize() const noexcept
  {
    return batchSize;
  }
  size_t GetInputSize() const noexcept
  {
    return size;
  }
  size_t GetOutputSize() const noexcept
  {
    return nextSize;
  }
  size_t GetTerminalSize() const noexcept
  {
    return terminalSize;
  }
};
} // namespace Deep
