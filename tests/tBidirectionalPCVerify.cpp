/**
 * @file tBidirectionalPCVerify.cpp
 * @brief Verifies bidirectional PC (FullPCNetworkT::SetUseBidirectional) end to end.
 *
 * 1. Gradients: one SGD weight step and one settling step must equal -lr*dE/dW and -ir*dE/dz of the
 *    reported energy, checked against central finite differences in double precision, for W, b, Wd,
 *    bd and every free state (input, hidden and terminal layer all unclamped).
 * 2. Learning: a small supervised problem trains, classifies, and generates class prototypes.
 * 3. A save/load round trip reproduces predictions and generations, and bad combinations throw.
 */
#include <cmath>
#include <cstdio>
#include <deepity/networks/FullPCNetworkT.h>
#include <deepity/utils/ModelIO.h>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace Deep;

namespace
{
int failures = 0;

void Check(bool ok, const char* what, double a = 0.0, double b = 0.0)
{
  std::printf("  [%s] %s", ok ? "PASS" : "FAIL", what);
  if (!ok)
    std::printf("  (%g vs %g)", a, b);
  std::printf("\n");
  failures += ok ? 0 : 1;
}

using NetD = FullPCNetworkT<double, double>;
using NetF = FullPCNetworkT<float, float>;
const ActivationType kTanh = ActivationType::TANH, kDTanh = ActivationType::dTANH;
const ActivationType kLin = ActivationType::LINEAR, kDLin = ActivationType::dLINEAR;

std::unique_ptr<NetD> MakeGradNet()
{
  auto n = std::make_unique<NetD>(2);
  n->AddLayer(4, 5, 3, 0.5, 1e-4, 0.0, 0.0, kTanh, kDTanh);
  n->AddLayer(5, 3, 3, 0.5, 1e-4, 0.0, 0.0, kTanh, kDTanh);
  n->AddLayer(3, 0, 3, 0.5, 1e-4, 0.0, 0.0, kLin, kDLin);
  n->SetUseBidirectional(true, 0.3, 0.7, kTanh);
  n->Compile();
  std::mt19937 rng(7);
  n->RandomizeWeights(rng);
  return n;
}

double Energy(NetD& n)
{
  double e = 0.0;
  for (auto& l : n.GetLayers())
    l->InvalidateMuCache();
  for (auto& l : n.GetLayers())
    e += l->CalculateState(true);
  return e;
}

/// @brief Compares an analytic gradient to a central finite difference of Energy(), entry by entry.
bool GradMatches(NetD& n, double* params, size_t count, const std::vector<double>& analytic,
                 const char* name)
{
  const double h = 1e-6;
  double worst = 0.0;
  for (size_t i = 0; i < count; ++i)
  {
    const double saved = params[i];
    params[i] = saved + h;
    const double up = Energy(n);
    params[i] = saved - h;
    const double down = Energy(n);
    params[i] = saved;
    const double fd = (up - down) / (2 * h);
    worst = (std::max)(worst, std::abs(analytic[i] - fd) / (1.0 + std::abs(fd)));
  }
  char label[96];
  std::snprintf(label, sizeof label, "%s matches finite differences (worst rel err %.2e)", name, worst);
  Check(worst < 1e-5, label, worst, 1e-5);
  return worst < 1e-5;
}

void RandomizeStates(NetD& n, std::mt19937& rng)
{
  std::normal_distribution<double> g(0.0, 1.0);
  for (auto& l : n.GetLayers())
    for (size_t i = 0; i < l->GetBatchSize() * l->GetInputSize(); ++i)
      l->GetBeliefs()[i] = g(rng);
}

void TestGradients()
{
  std::printf("Gradients vs finite differences (double)\n");
  auto n = MakeGradNet();
  std::mt19937 rng(11);
  RandomizeStates(*n, rng);

  // Weight gradients: an SGD step of size lr/batch moves W by -(lr/batch)*dE/dW.
  const double scale = 2.0 / 0.5;
  struct Param
  {
    double* p;
    size_t n;
    const char* name;
    std::vector<double> before;
  };
  std::vector<Param> params;
  for (size_t li = 0; li + 1 < n->GetLayers().size(); ++li)
  {
    auto& l = *n->GetLayers()[li];
    const size_t in = l.GetInputSize(), out = l.GetOutputSize();
    params.push_back({l.GetWeights(), in * out, li == 0 ? "W0" : "W1", {}});
    params.push_back({l.GetBiases(), out, li == 0 ? "b0" : "b1", {}});
    params.push_back({l.GetDownWeights(), in * out, li == 0 ? "Wd0" : "Wd1", {}});
    params.push_back({l.GetDownBiases(), in, li == 0 ? "bd0" : "bd1", {}});
  }
  for (auto& p : params)
    p.before.assign(p.p, p.p + p.n);
  n->UpdateWeights();
  std::vector<std::vector<double>> analytic;
  for (auto& p : params)
  {
    std::vector<double> g(p.n);
    for (size_t i = 0; i < p.n; ++i)
    {
      g[i] = -(p.p[i] - p.before[i]) * scale;
      p.p[i] = p.before[i];
    }
    analytic.push_back(g);
  }
  for (size_t k = 0; k < params.size(); ++k)
    GradMatches(*n, params[k].p, params[k].n, analytic[k], params[k].name);

  // State gradients: one settling step moves each free z by -ir*dE/dz.
  RandomizeStates(*n, rng);
  std::vector<std::vector<double>> zBefore;
  for (auto& l : n->GetLayers())
    zBefore.emplace_back(l->GetBeliefs(), l->GetBeliefs() + l->GetBatchSize() * l->GetInputSize());
  n->Step(false);
  // Restore every layer before any finite difference, so each one is evaluated at the original state.
  std::vector<std::vector<double>> stateGrad;
  for (size_t li = 0; li < n->GetLayers().size(); ++li)
  {
    auto& l = *n->GetLayers()[li];
    std::vector<double> g(zBefore[li].size());
    for (size_t i = 0; i < g.size(); ++i)
    {
      g[i] = -(l.GetBeliefs()[i] - zBefore[li][i]) / 1e-4;
      l.GetBeliefs()[i] = zBefore[li][i];
    }
    stateGrad.push_back(g);
  }
  const char* names[] = {"state z0 (input)", "state z1 (hidden)", "state z2 (terminal)"};
  for (size_t li = 0; li < n->GetLayers().size(); ++li)
    GradMatches(*n, n->GetLayers()[li]->GetBeliefs(), zBefore[li].size(), stateGrad[li], names[li]);
}

constexpr int kBatch = 30, kDim = 6, kClasses = 3;

std::vector<float> Prototype(int c)
{
  std::vector<float> p(kDim, -1.0f);
  p[2 * c] = p[2 * c + 1] = 1.0f;
  return p;
}

std::unique_ptr<NetF> MakeLearnNet(unsigned seed)
{
  auto n = std::make_unique<NetF>(kBatch);
  n->AddLayer(kDim, 12, kClasses, 3e-3f, 0.1f, 0.0f, 0.0f, ActivationType::TANH, ActivationType::dTANH);
  n->AddLayer(12, kClasses, kClasses, 3e-3f, 0.1f, 0.0f, 0.0f, ActivationType::TANH, ActivationType::dTANH);
  n->AddLayer(kClasses, 0, kClasses, 3e-3f, 0.1f, 0.0f, 0.0f, kLin, kDLin);
  n->SetUseBidirectional(true, 0.1f, 1.0f, kLin);
  n->SetOptimizer(OptimizerType::ADAM);
  n->Compile();
  std::mt19937 rng(seed);
  n->RandomizeWeights(rng);
  return n;
}

void MakeBatch(std::mt19937& rng, std::vector<float>& x, std::vector<float>& y, std::vector<int>& cls)
{
  std::normal_distribution<float> noise(0.0f, 0.25f);
  x.assign(kBatch * kDim, 0.0f);
  y.assign(kBatch * kClasses, 0.0f);
  cls.resize(kBatch);
  for (int b = 0; b < kBatch; ++b)
  {
    cls[b] = b % kClasses;
    const auto p = Prototype(cls[b]);
    for (int d = 0; d < kDim; ++d)
      x[b * kDim + d] = p[d] + noise(rng);
    y[b * kClasses + cls[b]] = 1.0f;
  }
}

double Cosine(const float* a, const std::vector<float>& b)
{
  double ab = 0, aa = 0, bb = 0;
  for (int i = 0; i < kDim; ++i)
  {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return ab / (std::sqrt(aa * bb) + 1e-12);
}

void TestLearningAndIO()
{
  std::printf("Learning, generation and save/load (float)\n");
  auto net = MakeLearnNet(1);
  std::mt19937 rng(3);
  std::vector<float> x, y;
  std::vector<int> cls;
  for (int step = 0; step < 600; ++step)
  {
    MakeBatch(rng, x, y, cls);
    net->TrainStep(x, y, 8);
  }

  MakeBatch(rng, x, y, cls);
  const std::vector<float> out = net->Predict(x, 50);
  int correct = 0;
  for (int b = 0; b < kBatch; ++b)
  {
    int arg = 0;
    for (int c = 1; c < kClasses; ++c)
      if (out[b * kClasses + c] > out[b * kClasses + arg])
        arg = c;
    correct += arg == cls[b];
  }
  Check(correct >= kBatch * 9 / 10, "classifies the synthetic task", correct, kBatch);

  std::vector<float> labels(kBatch * kClasses, 0.0f);
  for (int b = 0; b < kBatch; ++b)
    labels[b * kClasses + cls[b]] = 1.0f;
  const std::vector<float> gen = net->Generate(labels, 50);
  int nearest = 0;
  for (int b = 0; b < kBatch; ++b)
  {
    int best = 0;
    double bestCos = -2;
    for (int c = 0; c < kClasses; ++c)
    {
      const double cs = Cosine(&gen[b * kDim], Prototype(c));
      if (cs > bestCos)
      {
        bestCos = cs;
        best = c;
      }
    }
    nearest += best == cls[b];
  }
  Check(nearest >= kBatch * 9 / 10, "generates the requested class prototype", nearest, kBatch);

  const auto path = (std::filesystem::temp_directory_path() / "bpc_verify.safetensors").string();
  ModelIO::Save(*net, path, {});
  auto twin = MakeLearnNet(99);
  ModelIO::Load(*twin, path);
  std::filesystem::remove(path);
  const std::vector<float> out2 = twin->Predict(x, 50);
  const std::vector<float> gen2 = twin->Generate(labels, 50);
  Check(out == out2, "a reloaded model predicts identically");
  Check(gen == gen2, "a reloaded model generates identically");
}

void TestGuards()
{
  std::printf("Guards\n");
  auto net = std::make_unique<NetF>(2);
  net->AddLayer(3, 2, 2, 1e-3f, 0.1f, 0.0f, 0.0f, kTanh, kDTanh);
  net->AddLayer(2, 0, 2, 1e-3f, 0.1f, 0.0f, 0.0f, kLin, kDLin);
  net->SetUseBidirectional(true);
  bool threw = false;
  try { net->SetUseEPC(true); } catch (const std::invalid_argument&) { threw = true; }
  Check(threw, "ePC with bPC is rejected");

  auto plain = std::make_unique<NetF>(2);
  plain->AddLayer(3, 2, 2, 1e-3f, 0.1f, 0.0f, 0.0f, kTanh, kDTanh);
  plain->AddLayer(2, 0, 2, 1e-3f, 0.1f, 0.0f, 0.0f, kLin, kDLin);
  plain->Compile();
  threw = false;
  try { plain->Generate(std::vector<float>(4, 0.0f), 1); } catch (const std::logic_error&) { threw = true; }
  Check(threw, "generate() on a plain network is rejected");

  // Layer 1 is 5 wide in and 3 out, so residual connections cannot apply to it.
  auto narrow = std::make_unique<NetF>(2);
  narrow->AddLayer(4, 5, 3, 1e-3f, 0.1f, 0.0f, 0.0f, kTanh, kDTanh);
  narrow->AddLayer(5, 3, 3, 1e-3f, 0.1f, 0.0f, 0.0f, kTanh, kDTanh);
  narrow->AddLayer(3, 3, 3, 1e-3f, 0.1f, 0.0f, 0.0f, kTanh, kDTanh);
  narrow->AddLayer(3, 0, 3, 1e-3f, 0.1f, 0.0f, 0.0f, kLin, kDLin);
  narrow->SetUseResidualConnections(true);
  threw = false;
  try { narrow->Compile(); } catch (const std::invalid_argument&) { threw = true; }
  Check(threw, "residual width mismatch is rejected");

  threw = false;
  try { narrow->GetLayers()[0]->SetResidual(true); } catch (const std::invalid_argument&) { threw = true; }
  Check(threw, "layer-level SetResidual rejects a width mismatch");
}
} // namespace

int main()
{
  TestGradients();
  TestLearningAndIO();
  TestGuards();
  std::printf(failures == 0 ? "\nAll bidirectional PC checks passed.\n" : "\n%d check(s) FAILED.\n", failures);
  return failures == 0 ? 0 : 1;
}
