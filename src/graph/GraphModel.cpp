#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <deepity/backend/BackendT.h>
#include <deepity/graph/GraphModel.h>
#include <deepity/graph/Lowering.h>
#include <deepity/utils/DenormalGuard.h>
#include <deepity/utils/Optimize.h>
#include <set>
#include <stdexcept>

namespace Deep::graph
{

namespace
{
using Backend = IComputeBackendT<float, float>;

size_t Product(const std::vector<size_t>& shape)
{
  size_t n = 1;
  for (size_t d : shape)
    n *= d;
  return n;
}

double OpElements(const Op& o)
{
  switch (o.kind)
  {
  case OpKind::MatMul:
    return (double)o.M * o.K + (double)o.K * o.N + (double)o.M * o.N;
  case OpKind::Zero:
    return (double)o.n;
  case OpKind::Copy:
  case OpKind::Act:
  case OpKind::Scale:
  case OpKind::ActDeriv:
    return 2.0 * o.n;
  case OpKind::AddBias:
  case OpKind::BiasAct:
  case OpKind::Axpy:
    return 2.0 * o.n * (o.kind == OpKind::Axpy ? 1 : o.M);
  case OpKind::Mul:
  case OpKind::Error:
  case OpKind::ActDerivMul:
    return 3.0 * o.n;
  case OpKind::ErrorCE:
    return 3.0 * o.M * o.N;
  case OpKind::SumRows:
    return (double)o.M * o.N + o.N;
  case OpKind::Adam:
  case OpKind::AdamW:
    return 5.0 * o.n;
  case OpKind::AdamOuter:
    return 4.0 * (double)o.M * o.N;
  case OpKind::IncCounter:
    return 1.0;
  }
  return 0.0;
}

void Run(Backend& be, const std::vector<Op>& ops, bool first)
{
  for (const Op& op : ops)
  {
    if ((op.skipFirst && first) || (op.guard && *op.guard == 0.0f) ||
        (op.guard2 && *op.guard2 == 0.0f))
      continue;
    switch (op.kind)
    {
    case OpKind::Zero:
      be.Zero(op.dst, op.n);
      break;
    case OpKind::Copy:
      be.Copy(op.dst, op.a, op.n);
      break;
    case OpKind::MatMul:
    {
      const int lda = op.tA ? op.M : op.K;
      const int ldb = op.tB ? op.K : op.N;
      be.MatMul(
          op.tA, op.tB, op.M, op.N, op.K, op.Coef(), op.a, lda, op.b, ldb, op.beta, op.dst, op.N);
      break;
    }
    case OpKind::AddBias:
      be.AddBiasBroadcast(op.dst, op.a, (size_t)op.M, op.n);
      break;
    case OpKind::BiasAct:
      be.AddBiasActivation(op.act, op.dst, op.a, (size_t)op.M, op.n);
      break;
    case OpKind::Act:
      be.Activation(op.act, op.dst, op.n);
      break;
    case OpKind::ActDeriv:
      be.ActivationDerivativeIntoAccum(ToDerivativeType(op.act), op.dst, op.a, op.n);
      break;
    case OpKind::ActDerivMul:
      be.TryMultiplyActivationDerivativeFromActivated(ToDerivativeType(op.act), op.dst, op.a, op.b, op.n);
      break;
    case OpKind::Mul:
      be.MultiplyIntoAccum(op.dst, op.a, op.b, op.n);
      break;
    case OpKind::Axpy:
      be.AxpyInto(op.dst, op.a, op.n, op.Coef());
      break;
    case OpKind::Scale:
      be.Scale(op.dst, op.n, op.Coef());
      break;
    case OpKind::Error:
      be.ComputeError(op.dst, op.a, op.b, op.n);
      break;
    case OpKind::ErrorCE:
      be.ComputeSoftmaxCrossEntropyError(op.dst, op.a, op.b, (size_t)op.M, (size_t)op.N);
      break;
    case OpKind::SumRows:
      be.SumRowsAccum(op.dst, op.a, (size_t)op.M, (size_t)op.N);
      break;
    case OpKind::IncCounter:
      be.IncrementCounter(op.counter);
      break;
    case OpKind::Adam:
      be.AdamStep(op.dst, op.a, op.b, op.c, op.n, op.counter, op.scalarDev);
      break;
    case OpKind::AdamOuter:
      be.AdamStepOuterProduct(op.dst, op.a, op.d, (size_t)op.M, (size_t)op.N, op.c0, op.b, op.c,
                              op.counter, op.scalarDev, op.decay ? *op.decay : 0.0f);
      break;
    case OpKind::AdamW:
      be.AdamWStep(op.dst, op.a, op.b, op.c, op.n, op.counter, op.scalarDev, *op.decay);
      break;
    }
  }
}
} // namespace

namespace
{
constexpr uintptr_t kFakeBase = uintptr_t(1) << 40;
constexpr size_t kTempRegion = size_t(1) << 32;
constexpr size_t kAlign = 16;

float* Fake(size_t offset)
{
  return reinterpret_cast<float*>(kFakeBase + offset * sizeof(float));
}

size_t FakeOffset(const float* p)
{
  return (reinterpret_cast<uintptr_t>(p) - kFakeBase) / sizeof(float);
}
} // namespace

struct GraphModel::Impl
{
  std::unique_ptr<Backend> backend;
  DeviceType device = DeviceType::DEVICE_CPU;
  std::map<std::string, float*> scalarDev;
  std::vector<std::pair<float*, int>> identities;
  size_t batch = 0;
  float* arena = nullptr;
  GraphSpec spec;
  std::map<std::string, float> scalars;
  std::map<std::string, float*> param;
  std::map<std::string, size_t> paramSize;
  std::vector<float*> z, e, mu, pre;
  size_t persistentElems = 0;
  struct TempBuf
  {
    size_t offset, size, first, last, planned;
  };
  std::vector<TempBuf> temps;
  size_t tempVirtual = 0;
  size_t tempPlannedElems = 0;
  std::map<std::string, int*> counterOf;
  std::map<std::string, std::pair<float*, size_t>> slots;
  std::map<std::string, float*> shared;
  std::vector<Op> reset, project, terminalError, settle, feedback, update, seat;
  struct Job
  {
    int every;
    std::vector<Op> ops;
  };
  std::deque<Job> jobs;
  size_t steps = 0;
  void RunStep(int inferenceSteps);
  std::set<int> captured;
  bool captureFailed = false;
  int n = 0;
  int pc = 0;
  std::vector<std::vector<int>> inEdges, outEdges;
  std::vector<int> order;
  std::vector<float*> prev;
  std::map<int, std::vector<int>> temporalInto;
  std::vector<Op> carry, resetStream;
  bool updatesInside = false;
  bool fullReset = false;
  CompileReport report;

  void Layout();
  void Normalize();
  void Validate();
  void Compile();
  void Summarize();
  void Plan();
  float* Remap(float* p) const;
  std::vector<Op>& Program(Phase phase);
  std::vector<std::vector<Op>*> Programs();
  /// Appends the prediction of state `s` from its in-edges, then its activation.
  void Forward(std::vector<Op>& v, int s, bool skipFirst);
  /// Removes the pre-activation copies that nothing reads.
  void DropUnreadPre();
  void FuseBiasActivation();
  bool Cached(int s) const;
  float* Temp(size_t elems);
  float* Persistent(size_t elems);
  const float* Scalar(const std::string& name) const;
  size_t Width(int state) const
  {
    return spec.states[state].width;
  }
  size_t Elems(int state) const
  {
    return batch * Width(state);
  }
};

const float* GraphModel::Impl::Scalar(const std::string& name) const
{
  if (name.empty())
    return nullptr;
  auto it = scalars.find(name);
  if (it == scalars.end())
    throw std::invalid_argument("unknown scalar '" + name + "'");
  return &it->second;
}

void GraphModel::Impl::Normalize()
{
  std::vector<int> order(spec.edges.size());
  for (size_t i = 0; i < order.size(); ++i)
    order[i] = (int)i;
  std::stable_partition(order.begin(), order.end(), [&](int i) { return !spec.edges[i].temporal; });
  std::vector<int> newIndex(order.size());
  std::vector<EdgeSpec> sorted;
  for (size_t k = 0; k < order.size(); ++k)
  {
    newIndex[order[k]] = (int)k;
    sorted.push_back(spec.edges[order[k]]);
  }
  spec.edges = sorted;
  for (WeightRule& r : spec.weightRules)
    if (r.edge >= 0 && r.edge < (int)newIndex.size())
      r.edge = newIndex[r.edge];
  pc = (int)std::count_if(spec.edges.begin(), spec.edges.end(), [](const EdgeSpec& e) { return !e.temporal; });
  n = (int)spec.states.size() - 1;
  for (int k = pc; k < (int)spec.edges.size(); ++k)
    temporalInto[spec.edges[k].dst].push_back(k);
}

void GraphModel::Impl::Validate()
{
  if (n < 1)
    throw std::invalid_argument("GraphModel: a model needs an input and a terminal state");
  if (spec.states.front().role != Role::Input || spec.states.back().role != Role::Terminal)
    throw std::invalid_argument(
        "GraphModel: the first state must be the input, the last the terminal");
  for (int s = 1; s < n; ++s)
    if (spec.states[s].role != Role::Hidden)
      throw std::invalid_argument("GraphModel: only the first state is an input and only the last a terminal");
  for (size_t k = pc; k < spec.edges.size(); ++k)
  {
    const EdgeSpec& ed = spec.edges[k];
    auto w = spec.params.find(ed.W);
    if (ed.dst < 1 || ed.dst >= n || ed.src < 0 || ed.src >= n || !ed.b.empty() || ed.residual ||
        w == spec.params.end() || Product(w->second) != Width(ed.src) * Width(ed.dst))
      throw std::invalid_argument("GraphModel: a temporal edge must run into a hidden state, take no "
                                  "bias, and have a [dst, src] weight");
  }
  inEdges.assign(n + 1, {});
  outEdges.assign(n + 1, {});
  for (int i = 0; i < pc; ++i)
  {
    const EdgeSpec& ed = spec.edges[i];
    const std::string name = "edge " + std::to_string(i);
    if (ed.src < 0 || ed.src >= n || ed.dst < 1 || ed.dst > n || ed.src == ed.dst)
      throw std::invalid_argument("GraphModel: " + name + " must run from the input or a hidden state into a hidden or terminal state");
    if (ed.b.empty())
      throw std::invalid_argument("GraphModel: " + name + " needs a bias");
    if (ed.residual && Width(ed.src) != Width(ed.dst))
      throw std::invalid_argument("GraphModel: a residual edge needs equal widths");
    auto w = spec.params.find(ed.W);
    auto b = spec.params.find(ed.b);
    if (w == spec.params.end() || b == spec.params.end())
      throw std::invalid_argument("GraphModel: " + name + " names a missing param");
    if (Product(w->second) != Width(ed.src) * Width(ed.dst) || Product(b->second) != Width(ed.dst))
      throw std::invalid_argument("GraphModel: " + name + " has wrongly sized params");
    inEdges[ed.dst].push_back(i);
    outEdges[ed.src].push_back(i);
  }
  std::vector<int> waiting(n + 1, 0);
  for (int s = 1; s <= n; ++s)
  {
    if (inEdges[s].empty())
      throw std::invalid_argument("GraphModel: state " + spec.states[s].name + " has nothing predicting it");
    waiting[s] = (int)inEdges[s].size();
  }
  order.clear();
  std::vector<int> ready;
  for (int i : outEdges[0])
    if (--waiting[spec.edges[i].dst] == 0)
      ready.push_back(spec.edges[i].dst);
  while (!ready.empty())
  {
    const int s = ready.back();
    ready.pop_back();
    order.push_back(s);
    for (int i : outEdges[s])
      if (--waiting[spec.edges[i].dst] == 0)
        ready.push_back(spec.edges[i].dst);
  }
  if ((int)order.size() != n)
    throw std::invalid_argument("GraphModel: the predict edges contain a cycle, or a state is not reached from the input");
}

void GraphModel::Impl::Layout()
{
  for (size_t s = 0; s < spec.states.size(); ++s)
  {
    z.push_back(Persistent(Elems((int)s)));
    e.push_back(Persistent(Elems((int)s)));
  }
  mu.push_back(nullptr);
  pre.push_back(nullptr);
  for (int s = 1; s <= n; ++s)
  {
    mu.push_back(Persistent(Elems(s)));
    pre.push_back(Persistent(Elems(s)));
  }
  prev.assign(spec.states.size(), nullptr);
  for (size_t k = pc; k < spec.edges.size(); ++k)
    if (!prev[spec.edges[k].src])
    {
      const int src = spec.edges[k].src;
      prev[src] = Persistent(Elems(src));
      slots["state/" + spec.states[src].name] = {prev[src], Elems(src)};
    }
  std::map<std::string, std::string> aliases;
  for (const PsiRule& r : spec.psiRules)
    if (const auto& hook = Registry::Instance().PsiTarget(r.target).aliasOf)
      if (std::string of = hook(r); !of.empty())
        aliases[r.param] = of;
  for (const auto& [name, value] : scalars)
    scalarDev[name] = Persistent(1);
  for (const auto& [name, shape] : spec.params)
  {
    paramSize[name] = Product(shape);
    if (!aliases.count(name))
      param[name] = Persistent(paramSize[name]);
  }
  for (const auto& [name, of] : aliases)
  {
    auto target = spec.params.find(of);
    if (target == spec.params.end() || aliases.count(of) || target->second != spec.params.at(name))
      throw std::invalid_argument("GraphModel: " + name + " cannot share storage with " + of);
    param[name] = param.at(of);
  }
}

float* GraphModel::Impl::Persistent(size_t elems)
{
  float* p = Fake(persistentElems);
  persistentElems += elems;
  return p;
}

float* GraphModel::Impl::Temp(size_t elems)
{
  temps.push_back({kTempRegion + tempVirtual, elems, SIZE_MAX, 0, 0});
  tempVirtual += elems;
  return Fake(temps.back().offset);
}

std::vector<Op>& GraphModel::Impl::Program(Phase phase)
{
  switch (phase)
  {
  case Phase::Reset:
    return reset;
  case Phase::Project:
    return project;
  case Phase::TerminalError:
    return terminalError;
  case Phase::Settle:
    return settle;
  case Phase::Feedback:
    return feedback;
  case Phase::Update:
    return update;
  case Phase::Seat:
    return seat;
  case Phase::Periodic:
    return jobs.back().ops;
  }
  return update;
}

std::vector<std::vector<Op>*> GraphModel::Impl::Programs()
{
  std::vector<std::vector<Op>*> all{&reset, &project, &terminalError, &settle, &feedback, &update, &seat, &carry, &resetStream};
  for (Job& j : jobs)
    all.push_back(&j.ops);
  return all;
}

bool GraphModel::Impl::Cached(int s) const
{
  if (temporalInto.count(s))
    return false;
  return std::all_of(inEdges[s].begin(), inEdges[s].end(), [&](int i) { return spec.edges[i].src == 0; });
}

void GraphModel::Impl::Forward(std::vector<Op>& v, int s, bool skipFirst)
{
  const int B = (int)batch;
  const int outW = (int)Width(s);
  const size_t first = v.size();
  bool firstTerm = true;
  auto product = [&](float* src, const std::string& W, size_t srcWidth)
  {
    v.emplace_back();
    Op& mm = v.back();
    mm.kind = OpKind::MatMul, mm.tB = true, mm.beta = firstTerm ? 0.0f : 1.0f;
    mm.M = B, mm.N = outW, mm.K = (int)srcWidth;
    mm.a = src, mm.b = param.at(W), mm.dst = mu[s];
    firstTerm = false;
  };
  for (int i : inEdges[s])
    product(z[spec.edges[i].src], spec.edges[i].W, Width(spec.edges[i].src));
  if (auto t = temporalInto.find(s); t != temporalInto.end())
    for (int k : t->second)
      product(prev[spec.edges[k].src], spec.edges[k].W, Width(spec.edges[k].src));
  for (int i : inEdges[s])
  {
    v.emplace_back();
    Op& bias = v.back();
    bias.kind = OpKind::AddBias;
    bias.dst = mu[s], bias.a = param.at(spec.edges[i].b), bias.M = B, bias.n = outW;
  }
  v.emplace_back();
  Op& cp = v.back();
  cp.kind = OpKind::Copy;
  cp.dst = pre[s], cp.a = mu[s], cp.n = Elems(s);
  v.emplace_back();
  Op& act = v.back();
  act.kind = OpKind::Act;
  act.dst = mu[s], act.n = Elems(s), act.act = spec.states[s].act;
  for (int i : inEdges[s])
    if (spec.edges[i].residual)
    {
      v.emplace_back();
      Op& skip = v.back();
      skip.kind = OpKind::Axpy;
      skip.dst = mu[s], skip.a = z[spec.edges[i].src], skip.n = Elems(s);
    }
  if (skipFirst)
    for (size_t k = first; k < v.size(); ++k)
      v[k].skipFirst = true;
}

void GraphModel::Impl::DropUnreadPre()
{
  std::set<const float*> read;
  for (auto* program : Programs())
    for (const Op& o : *program)
      read.insert({o.a, o.b, o.c});
  for (int s = 1; s <= n; ++s)
  {
    if (read.count(pre[s]))
      continue;
    for (auto* program : Programs())
      program->erase(std::remove_if(program->begin(), program->end(),
                                    [&](const Op& o) { return o.kind == OpKind::Copy && o.dst == pre[s]; }),
                     program->end());
  }
}

void GraphModel::Impl::FuseBiasActivation()
{
  for (auto* program : Programs())
    for (size_t i = 0; i + 1 < program->size(); ++i)
    {
      Op& bias = (*program)[i];
      const Op& act = (*program)[i + 1];
      if (bias.kind != OpKind::AddBias || act.kind != OpKind::Act || act.dst != bias.dst ||
          act.n != (size_t)bias.M * bias.n || act.skipFirst != bias.skipFirst ||
          !backend->SupportsBiasActivation(act.act))
        continue;
      bias.kind = OpKind::BiasAct, bias.act = act.act;
      program->erase(program->begin() + i + 1);
    }
}

void GraphModel::Impl::Plan()
{
  auto find = [&](const float* p) -> TempBuf*
  {
    if (!p || FakeOffset(p) < kTempRegion)
      return nullptr;
    const size_t off = FakeOffset(p);
    auto it = std::upper_bound(
        temps.begin(), temps.end(), off, [](size_t v, const TempBuf& t) { return v < t.offset; });
    return it == temps.begin() ? nullptr : &*(it - 1);
  };
  size_t clock = 0;
  for (auto* program : Programs())
    for (Op& o : *program)
    {
      for (const float* p : {o.dst, o.a, o.b, o.c, o.d})
        if (TempBuf* t = find(p))
        {
          t->first = std::min(t->first, clock);
          t->last = std::max(t->last, clock);
        }
      ++clock;
    }

  std::vector<TempBuf*> order;
  for (TempBuf& t : temps)
    if (t.first != SIZE_MAX)
      order.push_back(&t);
  std::sort(order.begin(), order.end(), [](const TempBuf* x, const TempBuf* y) { return x->first < y->first; });
  std::vector<TempBuf*> placed;
  size_t planned = 0;
  for (TempBuf* t : order)
  {
    std::vector<TempBuf*> live;
    for (TempBuf* q : placed)
      if (q->last >= t->first && q->first <= t->last)
        live.push_back(q);
    std::sort(live.begin(), live.end(), [](const TempBuf* x, const TempBuf* y) { return x->planned < y->planned; });
    size_t at = 0;
    for (TempBuf* q : live)
    {
      if (at + t->size <= q->planned)
        break;
      at = std::max(at, (q->planned + q->size + kAlign - 1) / kAlign * kAlign);
    }
    t->planned = at;
    placed.push_back(t);
    planned = std::max(planned, at + t->size);
  }
  report.persistentBytes = persistentElems * sizeof(float);
  report.tempBytes = planned * sizeof(float);
  report.tempBytesUnshared = 0;
  for (const TempBuf& t : temps)
    if (t.first != SIZE_MAX)
      report.tempBytesUnshared += t.size * sizeof(float);
  tempPlannedElems = planned;
}

float* GraphModel::Impl::Remap(float* p) const
{
  if (!p)
    return nullptr;
  const size_t off = FakeOffset(p);
  if (off < kTempRegion)
    return arena + off;
  auto it = std::upper_bound(
      temps.begin(), temps.end(), off, [](size_t v, const TempBuf& t) { return v < t.offset; });
  const TempBuf& t = *(it - 1);
  return arena + persistentElems + t.planned + (off - t.offset);
}

Op& Builder::Emit(Phase phase, OpKind kind)
{
  auto& v = m.Program(phase);
  v.emplace_back();
  v.back().kind = kind;
  return v.back();
}

size_t Builder::Mark(Phase phase) const
{
  return m.Program(phase).size();
}

void Builder::BeginJob(int every)
{
  m.jobs.push_back({every, {}});
}

void Builder::Guard(Phase phase, size_t from, const float* scalar)
{
  auto& v = m.Program(phase);
  for (size_t k = from; k < v.size(); ++k)
    v[k].guard = scalar;
}

void Builder::TerminalError(Phase phase)
{
  const int n = Terminal();
  const StateSpec& t = m.spec.states[n];
  Op& er = Emit(phase, t.crossEntropy ? OpKind::ErrorCE : OpKind::Error);
  er.dst = m.e[n], er.a = m.z[n], er.b = m.mu[n], er.n = m.Elems(n), er.M = (int)m.batch;
  er.N = (int)t.width;
}

void Builder::Forward(Phase phase, int state, bool skipFirst)
{
  m.Forward(m.Program(phase), state, skipFirst);
}

float* Builder::Temp(size_t elems)
{
  return m.Temp(elems);
}

const float* Builder::ScalarDevice(const std::string& name) const
{
  return name.empty() ? nullptr : m.scalarDev.at(name);
}

float* Builder::Identity(int size)
{
  float* p = m.Persistent((size_t)size * size);
  m.identities.push_back({p, size});
  return p;
}

float* Builder::Persistent(size_t elems)
{
  return m.Persistent(elems);
}

float* Builder::Slot(const std::string& name, size_t elems)
{
  if (m.slots.count(name))
    throw std::invalid_argument("GraphModel: two optimizer buffers are both named " + name);
  float* p = m.Persistent(elems);
  m.slots[name] = {p, elems};
  return p;
}

int* Builder::Counter(const std::string& name)
{
  int* counter = reinterpret_cast<int*>(m.Persistent(1));
  m.counterOf[name] = counter;
  return counter;
}

float*& Builder::Shared(const std::string& key)
{
  return m.shared[key];
}

const float* Builder::Scalar(const std::string& name) const
{
  return m.Scalar(name);
}

const GraphSpec& Builder::Spec() const
{
  return m.spec;
}

int Builder::Batch() const
{
  return (int)m.batch;
}

int Builder::Terminal() const
{
  return m.n;
}

size_t Builder::Width(int state) const
{
  return m.Width(state);
}

size_t Builder::Elems(int state) const
{
  return m.Elems(state);
}

float* Builder::State(int state) const
{
  return m.z[state];
}

float* Builder::Error(int state) const
{
  return m.e[state];
}

float* Builder::Pre(int state) const
{
  return m.pre[state];
}

bool Builder::SupportsAdamOuterProduct() const
{
  return m.backend->SupportsAdamStepOuterProduct();
}

void Builder::ErrorTimesDerivative(Phase phase, int state, const float* err, float* dst)
{
  const ActivationType act = m.spec.states[state].act;
  const bool residual = std::any_of(
      m.inEdges[state].begin(), m.inEdges[state].end(), [&](int i) { return m.spec.edges[i].residual; });
  if (!residual && m.backend->SupportsActivationDerivativeFromActivated(ToDerivativeType(act)))
  {
    Op& fused = Emit(phase, OpKind::ActDerivMul);
    fused.dst = dst, fused.a = const_cast<float*>(err), fused.b = m.mu[state];
    fused.n = Elems(state), fused.act = act;
    return;
  }
  float* deriv = Temp(Elems(state));
  Op& d = Emit(phase, OpKind::ActDeriv);
  d.dst = deriv, d.a = m.pre[state], d.n = Elems(state), d.act = act;
  Op& mul = Emit(phase, OpKind::Mul);
  mul.dst = dst, mul.a = const_cast<float*>(err), mul.b = deriv, mul.n = Elems(state);
}

float* Builder::Mu(int state) const
{
  return m.mu[state];
}

const std::vector<int>& Builder::Order() const
{
  return m.order;
}

const std::vector<int>& Builder::OutEdges(int state) const
{
  return m.outEdges[state];
}

bool Builder::Cached(int state) const
{
  return m.Cached(state);
}

float* Builder::Param(const std::string& name) const
{
  return m.param.at(name);
}

size_t Builder::ParamElems(const std::string& name) const
{
  return m.paramSize.at(name);
}

void EmitGradient(Builder& b, Phase phase, const Gradient& g, float* dst, float alpha)
{
  if (g.sumRows)
  {
    Op& sr = b.Emit(phase, OpKind::SumRows);
    sr.dst = dst, sr.a = g.a, sr.M = g.rows, sr.N = g.cols;
    if (alpha < 0.0f)
    {
      Op& neg = b.Emit(phase, OpKind::Scale);
      neg.dst = dst, neg.n = (size_t)g.cols, neg.c0 = -1.0f;
    }
    return;
  }
  Op& mm = b.Emit(phase, OpKind::MatMul);
  mm.tA = g.tA, mm.M = g.M, mm.N = g.N, mm.K = g.K;
  mm.a = g.a, mm.b = g.b, mm.dst = dst, mm.c0 = alpha;
}

Registry::Registry()
{
  RegisterBuiltinRules(*this);
}

Registry& Registry::Instance()
{
  static Registry registry;
  return registry;
}

void Registry::RegisterOptimizer(const std::string& name, OptimizerDef def)
{
  optimizers[name] = std::move(def);
}

void Registry::RegisterErrorTerm(const std::string& name, ErrorTermDef def)
{
  errorTerms[name] = std::move(def);
}

void Registry::RegisterSettle(const std::string& name, SettleDef def)
{
  settles[name] = std::move(def);
}

void Registry::RegisterPeriodic(const std::string& name, PeriodicDef def)
{
  periodics[name] = std::move(def);
}

void Registry::RegisterPsiTarget(const std::string& name, PsiTargetDef def)
{
  psiTargets[name] = std::move(def);
}

namespace
{
template <typename Map> const typename Map::mapped_type& Find(const Map& map, const std::string& name, const char* what)
{
  auto it = map.find(name);
  if (it != map.end())
    return it->second;
  std::string known;
  for (const auto& entry : map)
    known += (known.empty() ? "" : ", ") + entry.first;
  throw std::invalid_argument(std::string("GraphModel: unknown ") + what + " '" + name + "' (known: " + known + ")");
}
} // namespace

const OptimizerDef& Registry::Optimizer(const std::string& name) const
{
  return Find(optimizers, name, "optimizer");
}

const ErrorTermDef& Registry::ErrorTermKind(const std::string& name) const
{
  return Find(errorTerms, name, "error term");
}

const SettleDef& Registry::Settle(const std::string& name) const
{
  return Find(settles, name, "settle mode");
}

const PeriodicDef& Registry::Periodic(const std::string& name) const
{
  return Find(periodics, name, "periodic job");
}

const PsiTargetDef& Registry::PsiTarget(const std::string& name) const
{
  return Find(psiTargets, name, "psi target");
}

void GraphModel::Impl::Compile()
{
  const int B = (int)batch;
  Builder b(*this);
  Registry& registry = Registry::Instance();

  const int ne = (int)spec.edges.size();
  const bool recurrent = !temporalInto.empty();
  std::vector<const WeightRule*> ruleOf(ne, nullptr);
  for (const WeightRule& r : spec.weightRules)
  {
    if (r.edge < 0 || r.edge >= ne || ruleOf[r.edge])
      throw std::invalid_argument("GraphModel: each edge needs exactly one weight rule");
    ruleOf[r.edge] = &r;
  }
  const bool learns = !spec.weightRules.empty();
  for (const PeriodicSpec& job : spec.periodic)
  {
    if (job.every < 1)
      throw std::invalid_argument("GraphModel: a periodic job needs every >= 1");
    b.BeginJob(job.every);
    registry.Periodic(job.kind).lower(b, job);
  }
  for (auto r = spec.psiRules.rbegin(); r != spec.psiRules.rend(); ++r)
    if (const auto& hook = registry.PsiTarget(r->target).seat)
      hook(b, *r, r->state);
  if (learns && std::any_of(ruleOf.begin(), ruleOf.end(), [](const WeightRule* r) { return r == nullptr; }))
    throw std::invalid_argument("GraphModel: each edge needs exactly one weight rule");
  for (const PsiRule& r : spec.psiRules)
    (void)Scalar(r.opt.lr);

  for (int i = 0; i < n; ++i)
  {
    reset.emplace_back();
    reset.back().kind = OpKind::Zero, reset.back().dst = e[i], reset.back().n = Elems(i);
  }

  for (int s : order)
  {
    Forward(project, s, false);
    if (s < n)
    {
      project.emplace_back();
      Op& cp = project.back();
      cp.kind = OpKind::Copy, cp.dst = z[s], cp.a = mu[s], cp.n = Elems(s);
    }
  }
  b.TerminalError(Phase::TerminalError);

  for (int s = 0; s < (int)prev.size(); ++s)
    if (prev[s])
    {
      carry.emplace_back();
      carry.back().kind = OpKind::Copy, carry.back().dst = prev[s], carry.back().a = z[s];
      carry.back().n = Elems(s);
      resetStream.emplace_back();
      resetStream.back().kind = OpKind::Zero, resetStream.back().dst = prev[s];
      resetStream.back().n = Elems(s);
    }
  if (recurrent && spec.settle == "epc")
    throw std::invalid_argument("GraphModel: ePC with temporal edges is not specified");

  const SettleDef& mode = registry.Settle(spec.settle);
  updatesInside = mode.updatesInside;
  fullReset = mode.fullReset;
  if (updatesInside && learns)
    for (const WeightRule& r : spec.weightRules)
      for (const ErrorTerm& t : r.error)
        if (t.apply == "sum")
          throw std::invalid_argument("GraphModel: feedback through the optimizer needs a settle mode that updates after settling");
  mode.lower(b);

  if (!learns)
    return;

  for (const PsiRule& pr : spec.psiRules)
    if (const auto& hook = registry.PsiTarget(pr.target).feedback)
      hook(b, pr, pr.state);

  std::vector<const float*> guards;
  bool refresh = false;
  for (const WeightRule& r : spec.weightRules)
    for (const ErrorTerm& t : r.error)
    {
      const ErrorTermDef& def = registry.ErrorTermKind(t.kind);
      if (!def.refreshGuard)
        continue;
      refresh = true;
      guards.push_back(def.refreshGuard(b, t));
    }
  if (refresh && !spec.compat.feedbackBeforeSettle)
  {
    const bool allGuarded = std::none_of(guards.begin(), guards.end(), [](const float* g) { return g == nullptr; });
    for (int s : order)
    {
      if (!updatesInside && Cached(s))
        continue;
      const size_t from = b.Mark(Phase::Feedback);
      b.Forward(Phase::Feedback, s, false);
      b.Guard(Phase::Feedback, from, allGuarded ? guards.front() : nullptr);
    }
  }
  if (refresh)
    for (const WeightRule& r : spec.weightRules)
      for (const ErrorTerm& t : r.error)
        if (const auto& hook = registry.ErrorTermKind(t.kind).feedback)
          hook(b, TermContext{r.edge, r, t});

  for (int s : order)
    if (!Cached(s))
      b.Forward(Phase::Update, s, false);
  for (int k = 0; k < ne; ++k)
  {
    const EdgeSpec& ed = spec.edges[k];
    const bool temporal = k >= pc;
    const WeightRule& rule = *ruleOf[k];
    const int dst = ed.dst;
    if (temporal && std::any_of(rule.error.begin(), rule.error.end(), [](const ErrorTerm& t) { return t.kind != "local"; }))
      throw std::invalid_argument("GraphModel: a temporal edge learns from its local error only");
    float* local = Temp(Elems(dst));
    b.ErrorTimesDerivative(Phase::Update, dst, e[dst], local);
    for (const ErrorTerm& t : rule.error)
      if (const auto& hook = registry.ErrorTermKind(t.kind).contribute)
        hook(b, TermContext{k, rule, t}, local);

    StepParam w, bias;
    w.name = ed.W, bias.name = ed.b;
    w.ptr = param.at(ed.W), w.n = paramSize.at(ed.W), w.decays = true;
    w.grad.tA = true, w.grad.M = (int)Width(dst), w.grad.N = (int)Width(ed.src), w.grad.K = B;
    w.grad.a = local, w.grad.b = temporal ? prev[ed.src] : z[ed.src];
    std::vector<StepParam> params{w};
    if (!temporal)
    {
      bias.ptr = param.at(ed.b), bias.n = paramSize.at(ed.b);
      bias.grad.sumRows = true, bias.grad.a = local, bias.grad.rows = B, bias.grad.cols = (int)Width(dst);
      params.push_back(bias);
    }
    registry.Optimizer(rule.opt.kind).lower(b, Phase::Update, rule.opt, params);

  }
  for (const PsiRule& pr : spec.psiRules)
    if (const auto& hook = registry.PsiTarget(pr.target).update)
      hook(b, pr, pr.state);
}

void GraphModel::Impl::Summarize()
{
  auto summarize = [&](const char* name, const std::vector<Op>& v)
  {
    PhaseReport p;
    p.name = name;
    p.ops = v.size();
    for (const Op& o : v)
    {
      if (o.kind == OpKind::MatMul)
        p.flops += 2.0 * o.M * o.N * o.K;
      p.bytesMoved += sizeof(float) * OpElements(o);
    }
    report.phases.push_back(p);
  };
  summarize("reset", reset);
  summarize("project", project);
  summarize("terminal error", terminalError);
  summarize("settle (one step)", settle);
  summarize("feedback", feedback);
  summarize("update", update);
}

GraphModel::GraphModel(const GraphSpec& spec, size_t batchSize, DeviceType device)
    : impl(std::make_unique<Impl>())
{
  Impl& m = *impl;
  m.device = device;
  m.backend = CreateBackendT<float, float>(device);
  m.batch = batchSize;
  m.backend->PrepareForBatchSize(batchSize);
  if (const char* capture = std::getenv("DEEPITY_GRAPH_CAPTURE"))
    m.captureFailed = std::string(capture) == "0";
  m.spec = spec;
  m.scalars = spec.scalars;
  m.Normalize();
  m.Validate();

  m.Layout();
  m.Compile();
  m.DropUnreadPre();
  m.FuseBiasActivation();
  m.Plan();
  m.Summarize();

  const size_t total = m.persistentElems + m.tempPlannedElems;
  m.arena = m.backend->Allocate(total);
  if (m.arena == nullptr)
    throw std::runtime_error("GraphModel: arena allocation failed");
  m.backend->Zero(m.arena, total);

  for (auto* program : m.Programs())
    for (Op& o : *program)
    {
      o.dst = m.Remap(o.dst), o.a = m.Remap(o.a), o.b = m.Remap(o.b), o.c = m.Remap(o.c), o.d = m.Remap(o.d);
      o.scalarDev = m.Remap(const_cast<float*>(o.scalarDev));
      o.counter = reinterpret_cast<int*>(m.Remap(reinterpret_cast<float*>(o.counter)));
    }
  for (auto& [name, p] : m.counterOf)
    p = reinterpret_cast<int*>(m.Remap(reinterpret_cast<float*>(p)));
  for (auto& [name, p] : m.scalarDev)
  {
    p = m.Remap(p);
    m.backend->CopyFromHost(p, &m.scalars.at(name), 1);
  }
  for (auto& [p, size] : m.identities)
  {
    p = m.Remap(p);
    std::vector<float> eye((size_t)size * size, 0.0f);
    for (int i = 0; i < size; ++i)
      eye[(size_t)i * size + i] = 1.0f;
    m.backend->CopyFromHost(p, eye.data(), eye.size());
  }
  for (auto* v : {&m.z, &m.e, &m.mu, &m.pre})
    for (float*& p : *v)
      p = m.Remap(p);
  for (auto& [name, slot] : m.slots)
    slot.first = m.Remap(slot.first);
  for (auto& [name, p] : m.param)
    p = m.Remap(p);
}

GraphModel::~GraphModel()
{
  impl->backend->Free(impl->arena);
}

void GraphModel::SetScalar(const std::string& name, float value)
{
  impl->scalars.at(name) = value;
  impl->captured.clear();
  impl->backend->CopyFromHost(impl->scalarDev.at(name), &value, 1);
}

float GraphModel::GetScalar(const std::string& name) const
{
  return impl->scalars.at(name);
}

size_t GraphModel::ParamSize(const std::string& name) const
{
  return impl->paramSize.at(name);
}

void GraphModel::SetParam(const std::string& name, const float* src, size_t n)
{
  if (n != ParamSize(name))
    throw std::invalid_argument("SetParam " + name + ": wrong element count");
  impl->backend->CopyFromHost(impl->param.at(name), src, n);
}

void GraphModel::GetParam(const std::string& name, float* dst, size_t n) const
{
  if (n != ParamSize(name))
    throw std::invalid_argument("GetParam " + name + ": wrong element count");
  impl->backend->CopyToHost(dst, impl->param.at(name), n);
}

void GraphModel::ResetStream()
{
  Run(*impl->backend, impl->resetStream, true);
}

void GraphModel::Predict(const float* x, float* out, bool advance)
{
  Impl& m = *impl;
  const int last = m.n;
  DenormalGuard denormals;
  DynamicThread((int)m.batch);

  m.backend->CopyFromHost(m.z.front(), x, m.Elems(0));
  Run(*m.backend, m.project, true);
  m.backend->CopyToHost(out, m.mu[last], m.Elems(last));
  if (advance)
    Run(*m.backend, m.carry, true);
}

const GraphSpec& GraphModel::Spec() const noexcept
{
  return impl->spec;
}

std::map<std::string, float> GraphModel::Scalars() const
{
  return impl->scalars;
}

std::vector<std::string> GraphModel::SlotNames() const
{
  std::vector<std::string> names;
  for (const auto& [name, slot] : impl->slots)
    names.push_back(name);
  return names;
}

size_t GraphModel::SlotSize(const std::string& name) const
{
  return impl->slots.at(name).second;
}

void GraphModel::GetSlot(const std::string& name, float* dst, size_t n) const
{
  const auto& slot = impl->slots.at(name);
  if (n != slot.second)
    throw std::invalid_argument("GetSlot " + name + ": wrong element count");
  impl->backend->CopyToHost(dst, slot.first, n);
}

void GraphModel::SetSlot(const std::string& name, const float* src, size_t n)
{
  const auto& slot = impl->slots.at(name);
  if (n != slot.second)
    throw std::invalid_argument("SetSlot " + name + ": wrong element count");
  impl->backend->CopyFromHost(slot.first, src, n);
}

std::map<std::string, int> GraphModel::Counters() const
{
  std::map<std::string, int> out;
  for (const auto& [name, p] : impl->counterOf)
    impl->backend->CopyCounterToHost(&out[name], p);
  return out;
}

void GraphModel::SetCounter(const std::string& name, int value)
{
  impl->backend->CopyCounterFromHost(impl->counterOf.at(name), &value);
}

size_t GraphModel::Steps() const noexcept
{
  return impl->steps;
}

void GraphModel::SetSteps(size_t steps) noexcept
{
  impl->steps = steps;
}

void GraphModel::Seat()
{
  DenormalGuard denormals;
  Run(*impl->backend, impl->seat, true);
}

void GraphModel::Impl::RunStep(int inferenceSteps)
{
  if (inferenceSteps < 1 || fullReset)
    Run(*backend, reset, true);
  Run(*backend, project, true);
  Run(*backend, terminalError, true);
  if (spec.compat.feedbackBeforeSettle)
    Run(*backend, feedback, true);
  for (int k = 0; k < inferenceSteps; ++k)
  {
    Run(*backend, settle, k == 0);
    if (updatesInside)
      Run(*backend, update, true);
  }
  if (!spec.compat.feedbackBeforeSettle)
    Run(*backend, feedback, true);
  if (!updatesInside)
    Run(*backend, update, true);
  Run(*backend, carry, true);
}

void GraphModel::TrainStep(const float* x, const float* y, int inferenceSteps)
{
  Impl& m = *impl;
  if (m.update.empty())
    throw std::logic_error("GraphModel: this spec has no weight rules, so it cannot train");
  const int last = m.n;
  DenormalGuard denormals;
  DynamicThread((int)m.batch);

  m.backend->CopyFromHost(m.z.front(), x, m.Elems(0));
  m.backend->CopyFromHost(m.z[last], y, m.Elems(last));
  const bool graphs = m.device == DeviceType::DEVICE_GPU && !m.captureFailed;
  const int slot = std::max(inferenceSteps, 0);
  if (graphs && m.captured.count(slot))
    m.backend->ReplayGraph(slot);
  else if (graphs)
  {
    m.backend->BeginGraphCapture(slot);
    m.RunStep(inferenceSteps);
    if (m.backend->EndGraphCapture(slot))
    {
      m.captured.insert(slot);
      m.backend->ReplayGraph(slot);
    }
    else
    {
      m.captureFailed = true;
      m.RunStep(inferenceSteps);
    }
  }
  else
    m.RunStep(inferenceSteps);
  m.backend->Synchronize();
  ++m.steps;
  for (const auto& job : m.jobs)
    if (m.steps % job.every == 0)
      Run(*m.backend, job.ops, true);
}

const CompileReport& GraphModel::Report() const noexcept
{
  return impl->report;
}

size_t GraphModel::BatchSize() const noexcept
{
  return impl->batch;
}

} // namespace Deep::graph
