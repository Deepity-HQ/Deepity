#pragma once
#include <cstddef>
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
enum class OptKind
{
  SGD,
  ADAM,
  ADAMW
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
};

struct ErrorTerm
{
  bool feedback = false;
  std::string via;
  int source = -1;
  bool sum = false;
  std::string lr;
  std::string decay;
};

struct OptSpec
{
  OptKind kind = OptKind::SGD;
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
  OptSpec opt;
};

struct GraphSpec
{
  std::map<std::string, float> scalars;
  std::vector<StateSpec> states;
  std::vector<EdgeSpec> edges;
  std::map<std::string, std::vector<size_t>> params;
  std::vector<WeightRule> weightRules;
  std::vector<PsiRule> psiRules;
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
  GraphModel(const GraphSpec& spec, size_t batchSize);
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
  void Predict(const float* x, float* out);

  const CompileReport& Report() const noexcept;
  size_t BatchSize() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace Deep::graph
