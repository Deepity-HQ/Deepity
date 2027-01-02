#pragma once
#include <deepity/graph/GraphModel.h>
#include <deepity/graph/Ops.h>
#include <functional>
#include <map>
#include <string>
#include <vector>

/**
 * @file Lowering.h
 * @brief The extension surface of the graph runtime. A rule is a function that appends primitive ops
 * through a Builder. Optimizers, error terms and Psi targets are looked up by the name a spec uses,
 * so a new one is registered without touching the compiler.
 */

namespace Deep::graph
{
enum class Phase
{
  Reset,
  Project,
  TerminalError,
  Settle,
  Feedback,
  Update,
  Seat,
  Periodic
};

/// @brief Appends ops and buffers to one model while it compiles. An Op reference from Emit() is
/// only valid until the next Emit() on the same phase.
class Builder
{
public:
  explicit Builder(GraphModel::Impl& model)
      : m(model)
  {
  }

  Op& Emit(Phase phase, OpKind kind);
  size_t Mark(Phase phase) const;
  /// Starts a job that runs after every `every`-th train step. Periodic ops go to the latest job.
  void BeginJob(int every);
  void Guard(Phase phase, size_t from, const float* scalar);
  /// Appends the prediction of `state` from its in-edges and its activation.
  void Forward(Phase phase, int state, bool skipFirst);
  void TerminalError(Phase phase);
  /// Appends the error of `state`, scaled by its precision when it has one.
  void EmitError(Phase phase, int state);

  float* Temp(size_t elems);
  float* Persistent(size_t elems);
  /// A persistent buffer that a trainable model file saves under `name`, starting at `init`.
  float* Slot(const std::string& name, size_t elems, float init = 0.0f);
  /// A step counter that a trainable model file saves under `name`.
  int* Counter(const std::string& name);
  float*& Shared(const std::string& key);

  const float* Scalar(const std::string& name) const;
  /// The same scalar in device memory, for ops that read a rate on the device.
  const float* ScalarDevice(const std::string& name) const;
  /// A persistent identity matrix of the given size.
  float* Identity(int size);
  const GraphSpec& Spec() const;
  int Batch() const;
  int Terminal() const;
  size_t Width(int state) const;
  size_t Elems(int state) const;
  /// The size of the error at a state's activation: larger than Elems() when the state is pooled.
  size_t LocalElems(int state) const;
  float* State(int state) const;
  float* Error(int state) const;
  float* Pre(int state) const;
  /// Whether the backend can step Adam on a one-sample gradient without storing it.
  bool SupportsAdamOuterProduct() const;
  /// Emits dst = err * f'(x) for a state, from its activation when the backend can and from
  /// its pre-activation otherwise.
  void ErrorTimesDerivative(Phase phase, int state, const float* err, float* dst);
  /// @brief True when the error at @p state needs no derivative (a linear prediction, no pooling), so it can
  /// be read as it is instead of being copied into a scratch buffer.
  bool ErrorIsItsOwnGradient(int state) const;
  float* Mu(int state) const;
  /// Non-input states in an order where every state comes after the states that predict it.
  const std::vector<int>& Order() const;
  const std::vector<int>& OutEdges(int state) const;
  /// True when the prediction of `state` is made once per sample and never recomputed: every edge into
  /// it comes from the input and it has no temporal edge.
  bool Cached(int state) const;
  float* Param(const std::string& name) const;
  size_t ParamElems(const std::string& name) const;

private:
  GraphModel::Impl& m;
};

/// @brief The geometry of a convolution edge, with the output size worked out from the input.
inline ConvGeom GeometryOf(const ConvSpec& c) noexcept
{
  ConvGeom g;
  g.inC = c.inC, g.inH = c.inH, g.inW = c.inW, g.outC = c.outC;
  g.kH = c.kH, g.kW = c.kW, g.strideH = c.strideH, g.strideW = c.strideW, g.padH = c.padH, g.padW = c.padW;
  g.outH = c.strideH > 0 ? (c.inH + 2 * c.padH - c.kH) / c.strideH + 1 : 0;
  g.outW = c.strideW > 0 ? (c.inW + 2 * c.padW - c.kW) / c.strideW + 1 : 0;
  return g;
}

/// @brief The ascent direction of one parameter, as either a matrix product or column sums.
struct Gradient
{
  bool sumRows = false;
  bool tA = false;
  int M = 0, N = 0, K = 0;
  float* a = nullptr;
  float* b = nullptr;
  int rows = 0, cols = 0;
  /// A convolution weight gradient (`a` is the input, `b` the local error) or the per-channel bias one.
  bool convFilter = false, convBias = false;
  ConvGeom geom;
  /// muPC edge scale, applied to a dense weight gradient only.
  float scale = 1.0f;
};

/// @brief One parameter handed to an optimizer. `fuse` asks it to add the gradient straight into the
/// parameter in one product, with no decay, as the Psi update does.
struct StepParam
{
  std::string name;
  float* ptr = nullptr;
  size_t n = 0;
  Gradient grad;
  bool decays = false;
  bool fuse = false;
};

void EmitGradient(Builder& b, Phase phase, const Gradient& g, float* dst, float alpha);

struct TermContext
{
  int edge;
  const WeightRule& rule;
  const ErrorTerm& term;
};

struct OptimizerDef
{
  std::function<void(Builder&, Phase, const OptSpec&, std::vector<StepParam>&)> lower;
};

/// @brief An error term may add ops to the Feedback phase, and to the Update phase where it joins the
/// local error. `refreshGuard` is set when the term needs the pre-activations refreshed first.
struct ErrorTermDef
{
  std::function<const float*(Builder&, const ErrorTerm&)> refreshGuard;
  std::function<void(Builder&, const TermContext&)> feedback;
  std::function<void(Builder&, const TermContext&, float* local)> contribute;
};

/// @brief A Psi target may share another param's storage, add ops after each weight update and at the
/// start of the feedback phase, and add to the seat program that places Psi exactly on its target.
struct PsiTargetDef
{
  /// Names the param this Psi shares storage with, or an empty string. Asked before buffers are laid out.
  std::function<std::string(const PsiRule&)> aliasOf;
  std::function<void(Builder&, const PsiRule&, int state)> update;
  std::function<void(Builder&, const PsiRule&, int state)> feedback;
  std::function<void(Builder&, const PsiRule&, int state)> seat;
};

/// @brief A precision scales a state's error before anything reads it. `error` emits the weighted error
/// into Error(state); `update` emits the precision's own learning step, and rebuilds the weighted error
/// when `reweight` is set.
struct PrecisionDef
{
  std::function<void(Builder&, Phase, int state)> error;
  std::function<void(Builder&, int state, bool reweight)> update;
};

struct PeriodicDef
{
  std::function<void(Builder&, const PeriodicSpec&)> lower;
};

/// @brief How beliefs settle. `lower` fills the Settle phase with one iteration. A mode with
/// `updatesInside` runs the weight update after every iteration and not after the last one. A mode with
/// `fullReset` starts every train step from zeroed errors.
struct SettleDef
{
  std::function<void(Builder&)> lower;
  bool updatesInside = false;
  bool fullReset = false;
};

class Registry
{
public:
  static Registry& Instance();

  void RegisterOptimizer(const std::string& name, OptimizerDef def);
  void RegisterErrorTerm(const std::string& name, ErrorTermDef def);
  void RegisterPsiTarget(const std::string& name, PsiTargetDef def);
  void RegisterPeriodic(const std::string& name, PeriodicDef def);
  void RegisterSettle(const std::string& name, SettleDef def);
  void RegisterPrecision(const std::string& name, PrecisionDef def);

  /// @throws std::invalid_argument naming the unknown kind and the registered ones.
  const OptimizerDef& Optimizer(const std::string& name) const;
  const ErrorTermDef& ErrorTermKind(const std::string& name) const;
  const PsiTargetDef& PsiTarget(const std::string& name) const;
  const PeriodicDef& Periodic(const std::string& name) const;
  const SettleDef& Settle(const std::string& name) const;
  const PrecisionDef& Precision(const std::string& name) const;

private:
  Registry();
  std::map<std::string, OptimizerDef> optimizers;
  std::map<std::string, ErrorTermDef> errorTerms;
  std::map<std::string, PsiTargetDef> psiTargets;
  std::map<std::string, PeriodicDef> periodics;
  std::map<std::string, SettleDef> settles;
  std::map<std::string, PrecisionDef> precisions;
};

void RegisterBuiltinRules(Registry& registry);

/// Emits, into `phase`, the ops that sum the step's energy into the scalar `out` (see
/// GraphModel::Energy()). `ones` is a vector of ones at least as wide as the widest state.
void LowerEnergy(Builder& b, Phase phase, float* out, float* ones);
} // namespace Deep::graph
