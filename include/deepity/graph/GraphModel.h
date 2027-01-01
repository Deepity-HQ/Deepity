#pragma once
#include <cstddef>
#include <deepity/backend/DeviceType.h>
#include <deepity/utils/ActivationType.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

/**
 * @file GraphModel.h
 * @brief A spec is validated, lowered to a flat list of backend calls, given a memory plan, and
 * run. float32, CPU, layered chains.
 */

namespace Deep::graph
{
enum class Role
{
  Input,
  Hidden,
  Terminal
};

/// @brief Scales a state's error by a learned precision. An empty `kind` means no weighting.
/// `order` says whether the precision learns before or after the weights of the same step.
struct PrecisionSpec
{
  std::string kind;
  std::string rate;
  std::string order = "after_weights";
};

/// @brief Max pooling applied to a state's activated prediction. The state's width is the pooled size and every
/// edge into it must be a convolution. `kH == 0` is no pooling.
struct PoolSpec
{
  int kH = 0, kW = 0, strideH = 1, strideW = 1;
};

struct StateSpec
{
  std::string name;
  size_t width = 0;
  Role role = Role::Hidden;
  ActivationType act = ActivationType::LINEAR;
  bool crossEntropy = false;
  PrecisionSpec precision;
  PoolSpec pool;
  /// A hidden state only. The activation applies to the belief: edges out of the state read act(z), and the
  /// prediction into it stays linear (mu = W act(z) + b downstream, the SimplePCN convention).
  bool beliefAct = false;
};

/// @brief Makes an edge a convolution. The source and destination states are read as channels * height *
/// width, the weight holds [outC, inC, kH, kW] and the bias one value per output channel. `inC == 0` is a
/// dense edge.
struct ConvSpec
{
  int inC = 0, inH = 0, inW = 0, outC = 0;
  int kH = 0, kW = 0, strideH = 1, strideW = 1, padH = 0, padW = 0;
};

struct EdgeSpec
{
  int src = 0;
  int dst = 0;
  std::string W;
  std::string b;
  bool residual = false;
  /// Reads the source as it was after the previous sample. Read-only for learning, no bias.
  bool temporal = false;
  ConvSpec conv;
  /// muPC forward scale: the edge predicts act(scale * W src + b), and the weight gradient and the error
  /// sent back through W carry the same factor. Dense predict edges only.
  float scale = 1.0f;
  /// A param the settling step sends the error back through in place of W, a fixed random matrix (feedback
  /// alignment). It has W's shape and nothing updates it. Empty means W itself.
  std::string back;
};

struct ErrorTerm
{
  std::string kind = "local";
  std::string via;
  int source = -1;
  std::string apply;
  std::string lr;
  std::string decay;
};

struct OptSpec
{
  std::string kind = "sgd";
  std::string lr;
  std::string decay;
  /// Extra named scalars for a rule that needs more than a rate, such as a momentum coefficient.
  std::map<std::string, std::string> args;
};

struct WeightRule
{
  int edge = 0;
  std::vector<ErrorTerm> error;
  OptSpec opt;
};

struct PsiRule
{
  std::string param;
  int state = 0;
  int source = 0;
  std::string target = "hebbian";
  OptSpec opt;
  std::string of;
  std::string above;
  std::string rate;
  /// Scales the hebbian update (muPC gives each Psi the scale of its state's out-edge). Plain SGD only.
  float scale = 1.0f;
};

/// @brief `feedbackBeforeSettle` reproduces DKPPCN: direct feedback runs before the settle steps, which
/// then recompute every prediction from the changed weights. `staleUpdate` reproduces the precision-weighted
/// network: the weights learn from the errors and derivatives of the last settle step, before its belief
/// update, with no refresh in between. `zeroStart` begins settling from zero hidden beliefs where the usual
/// start is the prediction.
struct Compat
{
  bool feedbackBeforeSettle = false;
  bool staleUpdate = false;
  bool zeroStart = false;
  /// The errors are recomputed from the final beliefs before the weights learn (GaussSeidelPCN), not read as the
  /// last settle step left them.
  bool freshErrors = false;
};

struct PeriodicSpec
{
  int every = 1;
  std::string kind;
  std::string rate;
  std::vector<std::string> params;
};

struct GraphSpec
{
  std::string settle = "plain";
  /// Name of the scalar holding the settling momentum, or empty for none. The hidden states' update
  /// direction is smoothed as v = beta v + (1 - beta) g before it moves z.
  std::string momentum;
  /// Adds ops that sum the energy of the errors the weights learn from into a device scalar, read with Energy().
  bool energy = false;
  Compat compat;
  std::map<std::string, float> scalars;
  std::vector<StateSpec> states;
  std::vector<EdgeSpec> edges;
  std::map<std::string, std::vector<size_t>> params;
  std::vector<WeightRule> weightRules;
  std::vector<PsiRule> psiRules;
  std::vector<PeriodicSpec> periodic;
};

struct PhaseReport
{
  std::string name;
  size_t ops = 0;
  double flops = 0;
  double bytesMoved = 0;
};

struct CompileReport
{
  std::vector<PhaseReport> phases;
  size_t persistentBytes = 0;
  size_t tempBytes = 0;
  size_t tempBytesUnshared = 0;
};

class GraphModel
{
public:
  /// @throws std::invalid_argument naming the problem
  /// @param device DEVICE_GPU needs a build with CUDA.
  GraphModel(const GraphSpec& spec, size_t batchSize, DeviceType device = DeviceType::DEVICE_CPU);
  ~GraphModel();
  GraphModel(const GraphModel&) = delete;
  GraphModel& operator=(const GraphModel&) = delete;

  /// @brief A rate change is a four-byte write: nothing is recompiled.
  void SetScalar(const std::string& name, float value);
  float GetScalar(const std::string& name) const;

  void SetParam(const std::string& name, const float* src, size_t n);
  void GetParam(const std::string& name, float* dst, size_t n) const;
  size_t ParamSize(const std::string& name) const;

  void TrainStep(const float* x, const float* y, int inferenceSteps);
  /// @brief With `advance` the carried states move on, so a stream can be run sample by sample.
  void Predict(const float* x, float* out, bool advance = false);
  /// @brief Clears the carried states, at the start of a new stream.
  void ResetStream();

  /// @brief The energy of the last training step: 0.5 * sum(error^2) over every state but the input, with a
  /// precision-weighted state adding 0.5 * sum(p * raw^2) - 0.5 * batch * sum(log p). It is measured on the final
  /// beliefs under the updated weights, at the end of the step, which costs one extra forward pass. Needs `GraphSpec::energy`, and reading it waits for the step to finish.
  float Energy() const;

  /// @brief Puts every Psi that follows a chain exactly on its target. Call after the params are set.
  void Seat();

  const GraphSpec& Spec() const noexcept;
  std::map<std::string, float> Scalars() const;

  /// @brief Optimizer buffers and step counters, which a trainable model file keeps so that training
  /// resumes exactly where it stopped. Names are stable for a given spec.
  std::vector<std::string> SlotNames() const;
  size_t SlotSize(const std::string& name) const;
  void GetSlot(const std::string& name, float* dst, size_t n) const;
  void SetSlot(const std::string& name, const float* src, size_t n);
  std::map<std::string, int> Counters() const;
  void SetCounter(const std::string& name, int value);
  /// @brief Train steps taken so far, which decides when the periodic jobs run.
  size_t Steps() const noexcept;
  void SetSteps(size_t steps) noexcept;

  const CompileReport& Report() const noexcept;
  size_t BatchSize() const noexcept;
  /// @brief Width of the input state.
  size_t InputWidth() const noexcept;
  /// @brief Width of the terminal state, which is what Predict returns per sample.
  size_t OutputWidth() const noexcept;

private:
  friend class Builder;
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace Deep::graph
