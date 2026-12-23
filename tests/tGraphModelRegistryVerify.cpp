#include <cmath>
#include <cstdio>
#include <deepity/graph/Lowering.h>
#include <string>
#include <vector>

using namespace Deep::graph;

namespace
{
GraphSpec MakeSpec(const std::string& optimizer)
{
  GraphSpec s;
  s.scalars = {{"lr", 1e-2f}, {"ir", 0.1f}, {"fl", 1e-2f}};
  s.states = {{"x", 6, Role::Input, Deep::ActivationType::LINEAR, false},
              {"h", 8, Role::Hidden, Deep::ActivationType::TANH, false},
              {"y", 3, Role::Terminal, Deep::ActivationType::LINEAR, false}};
  s.edges = {{0, 1, "W0", "b0"}, {1, 2, "W1", "b1"}};
  s.params = {{"W0", {8, 6}}, {"b0", {8}}, {"W1", {3, 8}}, {"b1", {3}}, {"Psi0", {6, 3}}, {"Psi1", {8, 3}}};
  for (int i = 0; i < 2; ++i)
  {
    WeightRule r;
    r.edge = i;
    r.error.push_back(ErrorTerm{});
    if (i == 0)
    {
      ErrorTerm t;
      t.kind = "feedback";
      t.via = "Psi1";
      t.source = 2;
      t.apply = "sum";
      r.error.push_back(t);
    }
    r.opt = {optimizer, "lr", ""};
    s.weightRules.push_back(r);
    s.psiRules.push_back({i == 0 ? "Psi0" : "Psi1", i, 2, "hebbian", {"sgd", "fl", ""}});
  }
  return s;
}

void Seed(GraphModel& m)
{
  for (const char* name : {"W0", "b0", "W1", "b1", "Psi0", "Psi1"})
  {
    std::vector<float> v(m.ParamSize(name));
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = 0.3f * std::sin(1.7f * (float)i + (float)name[0]);
    m.SetParam(name, v.data(), v.size());
  }
}

std::vector<float> Train(const std::string& optimizer)
{
  GraphModel m(MakeSpec(optimizer), 2);
  Seed(m);
  std::vector<float> x(12), y(6, 0.0f);
  for (int step = 0; step < 20; ++step)
  {
    for (size_t i = 0; i < x.size(); ++i)
      x[i] = std::cos(0.9f * (float)(i + step));
    y[0] = 1.0f, y[4] = 1.0f;
    m.TrainStep(x.data(), y.data(), 2);
  }
  std::vector<float> all;
  for (const char* name : {"W0", "b0", "W1", "b1", "Psi0", "Psi1"})
  {
    std::vector<float> v(m.ParamSize(name));
    m.GetParam(name, v.data(), v.size());
    all.insert(all.end(), v.begin(), v.end());
  }
  return all;
}
} // namespace

int main()
{
  bool ok = true;
  auto report = [&](bool pass, const char* what)
  {
    std::printf("%s: %s\n", pass ? "PASSED" : "FAILED", what);
    ok = ok && pass;
  };

  Registry::Instance().RegisterOptimizer(
      "myaxpy",
      {[](Builder& b, Phase phase, const OptSpec& opt, std::vector<StepParam>& params)
       {
         for (StepParam& q : params)
         {
           float* g = b.Temp(q.n);
           EmitGradient(b, phase, q.grad, g, 1.0f);
           Op& ax = b.Emit(phase, OpKind::Axpy);
           ax.dst = q.ptr, ax.a = g, ax.n = q.n, ax.scalar = b.Scalar(opt.lr);
           ax.c0 = 0.0f, ax.c1 = 1.0f / (float)b.Batch();
         }
       }});

  const std::vector<float> builtin = Train("sgd"), custom = Train("myaxpy");
  report(builtin.size() == custom.size() && builtin == custom,
         "an optimizer registered from outside trains identically to the built-in one");

  bool changed = false;
  GraphModel before(MakeSpec("sgd"), 2);
  Seed(before);
  std::vector<float> w0(before.ParamSize("W0")), w1(w0.size());
  before.GetParam("W0", w0.data(), w0.size());
  const std::vector<float> trained = Train("myaxpy");
  for (size_t i = 0; i < w0.size(); ++i)
    changed = changed || trained[i] != w0[i];
  report(changed, "the registered optimizer actually changed the weights");

  try
  {
    GraphModel bad(MakeSpec("nope"), 2);
    report(false, "an unknown optimizer is refused");
  }
  catch (const std::invalid_argument& e)
  {
    const std::string what = e.what();
    report(what.find("unknown optimizer 'nope'") != std::string::npos && what.find("sgd") != std::string::npos,
           "an unknown optimizer is refused and the message lists the known ones");
  }
  return ok ? 0 : 1;
}
