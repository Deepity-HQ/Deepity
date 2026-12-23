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

struct StateSpec
{
  std::string name;
  size_t width = 0;
  Role role = Role::Hidden;
  ActivationType act = ActivationType::LINEAR;
  bool crossEntropy = false;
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
};

/// @brief `feedbackBeforeSettle` reproduces DKPPCN: direct feedback runs before the settle steps, which
/// then recompute every prediction from the changed weights.
struct Compat
{
  bool feedbackBeforeSettle = false;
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

private:
  friend class Builder;
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace Deep::graph
