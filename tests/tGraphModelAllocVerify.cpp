#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <cstdio>
#include <cstdlib>
#include <deepity/graph/GraphModel.h>
#include <string>
#include <vector>

#if defined(__GLIBC__) && defined(__linux__)
extern "C"
{
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void* __libc_memalign(size_t, size_t);
}

static std::atomic<bool> g_counting{false};
static std::atomic<long> g_allocations{0};
static std::atomic<long> g_runtime{0};
static thread_local bool t_inHook = false;

static void Count()
{
  if (!g_counting.load(std::memory_order_relaxed) || t_inHook)
    return;
  t_inHook = true;
  void* frames[24];
  const int depth = backtrace(frames, 24);
  bool fromRuntime = false;
  for (int i = 0; i < depth && !fromRuntime; ++i)
  {
    Dl_info info;
    fromRuntime = dladdr(frames[i], &info) && info.dli_fname && std::strstr(info.dli_fname, "libgomp");
  }
  (fromRuntime ? g_runtime : g_allocations).fetch_add(1, std::memory_order_relaxed);
  t_inHook = false;
}

extern "C"
{
void* malloc(size_t n)
{
  Count();
  return __libc_malloc(n);
}
void* calloc(size_t a, size_t b)
{
  Count();
  return __libc_calloc(a, b);
}
void* realloc(void* p, size_t n)
{
  Count();
  return __libc_realloc(p, n);
}
void* memalign(size_t al, size_t n)
{
  Count();
  return __libc_memalign(al, n);
}
void* aligned_alloc(size_t al, size_t n)
{
  Count();
  return __libc_memalign(al, n);
}
int posix_memalign(void** out, size_t al, size_t n)
{
  Count();
  *out = __libc_memalign(al, n);
  return *out ? 0 : 12;
}
}
#endif

using namespace Deep;
using namespace Deep::graph;

namespace
{
GraphSpec MakeSpec(const std::string& kind, bool sum)
{
  GraphSpec s;
  s.scalars = {{"lr", 1e-3f}, {"ir", 0.1f}, {"fl", 1e-3f}, {"decay", 1e-3f}};
  s.states = {{"x", 6, Role::Input, ActivationType::LINEAR, false},
              {"h", 8, Role::Hidden, ActivationType::TANH, false},
              {"y", 3, Role::Terminal, ActivationType::LINEAR, true}};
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
      t.apply = sum ? "sum" : "sgd";
      t.lr = "fl";
      t.decay = "decay";
      r.error.push_back(t);
    }
    r.opt = {kind, "lr", "decay"};
    s.weightRules.push_back(r);
    s.psiRules.push_back({i == 0 ? "Psi0" : "Psi1", i, 2, "hebbian", {kind, "fl", "decay"}});
  }
  return s;
}

bool Check(const char* name, const std::string& kind, bool sum, int inferenceSteps)
{
  const size_t B = 4;
  GraphModel model(MakeSpec(kind, sum), B);
  std::vector<float> x(B * 6, 0.5f), y(B * 3, 0.0f), out(B * 3);
  for (size_t i = 0; i < B; ++i)
    y[i * 3] = 1.0f;
  for (int i = 0; i < 5; ++i)
  {
    model.TrainStep(x.data(), y.data(), inferenceSteps);
    model.Predict(x.data(), out.data());
  }
#if defined(__GLIBC__) && defined(__linux__)
  void* warm[2];
  backtrace(warm, 2);
  g_allocations = 0;
  g_runtime = 0;
  g_counting = true;
  for (int i = 0; i < 50; ++i)
  {
    model.TrainStep(x.data(), y.data(), inferenceSteps);
    model.Predict(x.data(), out.data());
  }
  g_counting = false;
  const long n = g_allocations.load();
  const long inOpenMP = g_runtime.load();
#else
  const long n = 0, inOpenMP = 0;
#endif
  std::printf("%s: %s (%ld allocations in 50 train steps and 50 predicts, plus %ld inside libgomp)\n",
              n == 0 ? "PASSED" : "FAILED", name, n, inOpenMP);
  return n == 0;
}
} // namespace

int main()
{
#if !(defined(__GLIBC__) && defined(__linux__))
  std::printf("allocation counting needs glibc on Linux, so nothing was checked\n");
#endif
  bool ok = true;
  ok &= Check("SGD, direct feedback, T=2", "sgd", false, 2);
  ok &= Check("AdamW, direct feedback, T=2", "adamw", false, 2);
  ok &= Check("AdamW, feedback through the optimizer, T=3", "adamw", true, 3);
  ok &= Check("Adam, T=0", "adam", false, 0);
  return ok ? 0 : 1;
}
