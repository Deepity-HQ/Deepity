#include <algorithm>
#include <cstdint>
#include <deepity/backend/CPUBackendT.h>
#include <deepity/graph/GraphModel.h>
#include <deepity/utils/DenormalGuard.h>
#include <deepity/utils/Optimize.h>
#include <stdexcept>

namespace Deep::graph
{

namespace
{
using Backend = CPUBackendT<float, float>;

enum class OpKind
{
  Zero,
  Copy,
  MatMul,
  AddBias,
  Act,
  ActDeriv,
  Mul,
  Axpy,
  Scale,
  Error,
  ErrorCE,
  SumRows,
  IncCounter,
  Adam,
  AdamW
};

struct Op
{
  OpKind kind = OpKind::Zero;
  float* dst = nullptr;
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  size_t n = 0;
  int M = 0, N = 0, K = 0;
  bool tA = false, tB = false;
  float beta = 0.0f;
  ActivationType act = ActivationType::LINEAR;
  const float* scalar = nullptr;
  float c0 = 1.0f, c1 = 0.0f;
  const float* guard = nullptr;
  const float* guard2 = nullptr;
  const float* decay = nullptr;
  int* counter = nullptr;
  bool skipFirst = false;

  float Coef() const noexcept
  {
    return scalar ? c0 + c1 * *scalar : c0;
  }
};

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
  case OpKind::Axpy:
    return 2.0 * o.n * (o.kind == OpKind::AddBias ? o.M : 1);
  case OpKind::Mul:
  case OpKind::Error:
    return 3.0 * o.n;
  case OpKind::ErrorCE:
    return 3.0 * o.M * o.N;
  case OpKind::SumRows:
    return (double)o.M * o.N + o.N;
  case OpKind::Adam:
  case OpKind::AdamW:
    return 5.0 * o.n;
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
    case OpKind::Act:
      be.Activation(op.act, op.dst, op.n);
      break;
    case OpKind::ActDeriv:
      be.ActivationDerivativeIntoAccum(ToDerivativeType(op.act), op.dst, op.a, op.n);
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
      be.AdamStep(op.dst, op.a, op.b, op.c, op.n, op.counter, op.scalar);
      break;
    case OpKind::AdamW:
      be.AdamWStep(op.dst, op.a, op.b, op.c, op.n, op.counter, op.scalar, *op.decay);
      break;
    }
  }
}
} // namespace

struct GraphModel::Impl
{
  Backend backend;
  size_t batch = 0;
  float* arena = nullptr;
  GraphSpec spec;
  std::map<std::string, float> scalars;
  std::map<std::string, float*> param;
  std::map<std::string, size_t> paramSize;
  std::vector<float*> z, e, mu, pre, mW, vW, mB, vB, proj, mPsi, vPsi;
  size_t persistentElems = 0;
  struct TempBuf
  {
    size_t offset, size, first, last, planned;
  };
  std::vector<TempBuf> temps;
  size_t tempVirtual = 0;
  size_t tempPlannedElems = 0;
  std::vector<int> counters;
  std::vector<const WeightRule*> ruleOf;
  std::vector<Op> reset, project, terminalError, settle, feedback, update;
  CompileReport report;

  void Layout();
  float* Temp(size_t elems);
  void Plan();
  float* Remap(float* p) const;
  std::vector<std::vector<Op>*> Programs();
  void Validate() const;
  void Compile();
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

void GraphModel::Impl::Validate() const
{
  const size_t n = spec.edges.size();
  if (n == 0 || spec.states.size() != n + 1)
    throw std::invalid_argument("GraphModel: expected a chain, one more state than edges");
  if (spec.states.front().role != Role::Input || spec.states.back().role != Role::Terminal)
    throw std::invalid_argument(
        "GraphModel: the first state must be the input, the last the terminal");
  for (size_t i = 0; i < n; ++i)
  {
    const EdgeSpec& ed = spec.edges[i];
    if (ed.src != (int)i || ed.dst != (int)i + 1)
      throw std::invalid_argument("GraphModel: edge " + std::to_string(i) + " must run state " +
                                  std::to_string(i) + " to " + std::to_string(i + 1));
    if (ed.b.empty())
      throw std::invalid_argument("GraphModel: edge " + std::to_string(i) + " needs a bias");
    auto w = spec.params.find(ed.W);
    auto b = spec.params.find(ed.b);
    if (w == spec.params.end() || b == spec.params.end())
      throw std::invalid_argument("GraphModel: edge " + std::to_string(i) +
                                  " names a missing param");
    if (Product(w->second) != Width(ed.src) * Width(ed.dst) || Product(b->second) != Width(ed.dst))
      throw std::invalid_argument("GraphModel: edge " + std::to_string(i) +
                                  " has wrongly sized params");
  }
}

constexpr uintptr_t kFakeBase = uintptr_t(1) << 40;

float* Fake(size_t offset)
{
  return reinterpret_cast<float*>(kFakeBase + offset * sizeof(float));
}

size_t FakeOffset(const float* p)
{
  return (reinterpret_cast<uintptr_t>(p) - kFakeBase) / sizeof(float);
}

void GraphModel::Impl::Layout()
{
  size_t offset = 0;
  auto carve = [&](size_t count)
  {
    float* p = Fake(offset);
    offset += count;
    return p;
  };
  const bool adam = std::any_of(spec.weightRules.begin(),
                                spec.weightRules.end(),
                                [](const WeightRule& r) { return r.opt.kind != OptKind::SGD; });

  for (size_t s = 0; s < spec.states.size(); ++s)
  {
    z.push_back(carve(Elems((int)s)));
    e.push_back(carve(Elems((int)s)));
  }
  for (const EdgeSpec& ed : spec.edges)
  {
    mu.push_back(carve(Elems(ed.dst)));
    pre.push_back(carve(Elems(ed.dst)));
  }
  for (const auto& [name, shape] : spec.params)
  {
    paramSize[name] = Product(shape);
    param[name] = carve(paramSize[name]);
  }
  if (adam)
    for (const EdgeSpec& ed : spec.edges)
    {
      mW.push_back(carve(paramSize.at(ed.W)));
      vW.push_back(carve(paramSize.at(ed.W)));
      mB.push_back(carve(paramSize.at(ed.b)));
      vB.push_back(carve(paramSize.at(ed.b)));
    }
  for (const PsiRule& r : spec.psiRules)
  {
    const bool moments = r.opt.kind != OptKind::SGD;
    mPsi.push_back(moments ? carve(paramSize.at(r.param)) : nullptr);
    vPsi.push_back(moments ? carve(paramSize.at(r.param)) : nullptr);
  }
  persistentElems = offset;
  report.persistentBytes = offset * sizeof(float);
}

float* GraphModel::Impl::Temp(size_t elems)
{
  temps.push_back({persistentElems + tempVirtual, elems, SIZE_MAX, 0, 0});
  tempVirtual += elems;
  return Fake(temps.back().offset);
}

std::vector<std::vector<Op>*> GraphModel::Impl::Programs()
{
  return {&reset, &project, &terminalError, &settle, &feedback, &update};
}

void GraphModel::Impl::Plan()
{
  auto find = [&](const float* p) -> TempBuf*
  {
    if (!p || FakeOffset(p) < persistentElems)
      return nullptr;
    const size_t off = FakeOffset(p);
    auto it = std::upper_bound(temps.begin(), temps.end(), off,
                               [](size_t v, const TempBuf& t) { return v < t.offset; });
    return it == temps.begin() ? nullptr : &*(it - 1);
  };
  size_t clock = 0;
  for (auto* program : Programs())
    for (Op& o : *program)
    {
      for (const float* p : {o.dst, o.a, o.b, o.c})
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
  constexpr size_t kAlign = 16;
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
  if (off < persistentElems)
    return arena + off;
  auto it = std::upper_bound(temps.begin(), temps.end(), off,
                             [](size_t v, const TempBuf& t) { return v < t.offset; });
  const TempBuf& t = *(it - 1);
  return arena + persistentElems + t.planned + (off - t.offset);
}

void GraphModel::Impl::Compile()
{
  const int n = (int)spec.edges.size();
  const int B = (int)batch;

  ruleOf.assign(n, nullptr);
  for (const WeightRule& r : spec.weightRules)
  {
    if (r.edge < 0 || r.edge >= n || ruleOf[r.edge])
      throw std::invalid_argument("GraphModel: each edge needs exactly one weight rule");
    ruleOf[r.edge] = &r;
  }
  if (!spec.weightRules.empty() &&
      std::any_of(ruleOf.begin(), ruleOf.end(), [](const WeightRule* r) { return r == nullptr; }))
    throw std::invalid_argument("GraphModel: each edge needs exactly one weight rule");
  for (const PsiRule& r : spec.psiRules)
    (void)Scalar(r.opt.lr);
  counters.assign(n + spec.psiRules.size(), 0);
  proj.assign(n, nullptr);

  auto op = [](std::vector<Op>& v, OpKind kind)
  {
    v.emplace_back();
    v.back().kind = kind;
    return &v.back();
  };
  auto forward = [&](std::vector<Op>& v, int i, bool skipFirst)
  {
    const EdgeSpec& ed = spec.edges[i];
    const int inW = (int)Width(ed.src), outW = (int)Width(ed.dst);
    Op* mm = op(v, OpKind::MatMul);
    mm->tB = true;
    mm->M = B, mm->N = outW, mm->K = inW;
    mm->a = z[ed.src], mm->b = param.at(ed.W), mm->dst = mu[i];
    Op* bias = op(v, OpKind::AddBias);
    bias->dst = mu[i], bias->a = param.at(ed.b), bias->M = B, bias->n = outW;
    Op* cp = op(v, OpKind::Copy);
    cp->dst = pre[i], cp->a = mu[i], cp->n = Elems(ed.dst);
    Op* act = op(v, OpKind::Act);
    act->dst = mu[i], act->n = Elems(ed.dst), act->act = spec.states[ed.dst].act;
    if (skipFirst)
      for (size_t k = v.size() - 4; k < v.size(); ++k)
        v[k].skipFirst = true;
  };
  auto terminalErr = [&](std::vector<Op>& v)
  {
    const StateSpec& t = spec.states[n];
    Op* er = op(v, t.crossEntropy ? OpKind::ErrorCE : OpKind::Error);
    er->dst = e[n], er->a = z[n], er->b = mu[n - 1], er->n = Elems(n), er->M = B,
    er->N = (int)t.width;
  };

  for (int i = 0; i < n; ++i)
    op(reset, OpKind::Zero)->dst = e[i], reset.back().n = Elems(i);

  for (int i = 0; i < n; ++i)
  {
    forward(project, i, false);
    if (i + 1 < n)
    {
      Op* cp = op(project, OpKind::Copy);
      cp->dst = z[i + 1], cp->a = mu[i], cp->n = Elems(i + 1);
    }
  }
  terminalErr(terminalError);

  for (int i = 1; i < n; ++i)
    forward(settle, i, true);
  for (int i = 1; i < n; ++i)
  {
    Op* er = op(settle, OpKind::Error);
    er->dst = e[i], er->a = z[i], er->b = mu[i - 1], er->n = Elems(i);
  }
  terminalErr(settle);
  for (int i = 1; i < n; ++i)
  {
    const int up = i + 1;
    float* deriv = Temp(Elems(up));
    float* local = Temp(Elems(up));
    float* scratch = Temp(Elems(i));
    Op* d = op(settle, OpKind::ActDeriv);
    d->dst = deriv, d->a = pre[i], d->n = Elems(up), d->act = spec.states[up].act;
    Op* m = op(settle, OpKind::Mul);
    m->dst = local, m->a = e[up], m->b = deriv, m->n = Elems(up);
    Op* mm = op(settle, OpKind::MatMul);
    mm->M = B, mm->N = (int)Width(i), mm->K = (int)Width(up);
    mm->a = local, mm->b = param.at(spec.edges[i].W), mm->dst = scratch;
    Op* ax = op(settle, OpKind::Axpy);
    ax->dst = scratch, ax->a = e[i], ax->n = Elems(i), ax->c0 = -1.0f;
    Op* zu = op(settle, OpKind::Axpy);
    zu->dst = z[i], zu->a = scratch, zu->n = Elems(i), zu->scalar = Scalar("ir"), zu->c0 = 0.0f,
    zu->c1 = 1.0f;
  }

  auto guardFrom = [](std::vector<Op>& v, size_t from, const float* g)
  {
    for (size_t k = from; k < v.size(); ++k)
      v[k].guard = g;
  };
  const ErrorTerm* firstFeedback = nullptr;
  bool anySum = false;
  for (const WeightRule& r : spec.weightRules)
    for (const ErrorTerm& t : r.error)
      if (t.feedback)
      {
        firstFeedback = firstFeedback ? firstFeedback : &t;
        anySum = anySum || t.sum;
      }
  if (firstFeedback)
  {
    const float* refreshGuard = anySum ? nullptr : Scalar(firstFeedback->lr);
    for (int i = 1; i < n; ++i)
    {
      const size_t from = feedback.size();
      forward(feedback, i, false);
      guardFrom(feedback, from, refreshGuard);
    }
    for (const WeightRule& r : spec.weightRules)
      for (const ErrorTerm& t : r.error)
      {
        if (!t.feedback)
          continue;
        const int i = r.edge;
        if (i + 1 >= n || t.source != n || !spec.params.count(t.via) ||
            paramSize.at(t.via) != Width(i + 1) * Width(n))
          throw std::invalid_argument("GraphModel: a feedback term needs the terminal as its source, a hidden destination and a [width, terminal] param");
        const EdgeSpec& ed = spec.edges[i];
        float* projRaw = Temp(Elems(i + 1));
        float* deriv = Temp(Elems(i + 1));
        float* gradW = t.sum ? nullptr : Temp(paramSize.at(ed.W));
        proj[i] = Temp(Elems(i + 1));
        const float* fl = t.sum ? nullptr : Scalar(t.lr);
        const size_t from = feedback.size();
        Op* pr = op(feedback, OpKind::MatMul);
        pr->tB = true;
        pr->M = B, pr->N = (int)Width(i + 1), pr->K = (int)Width(n);
        pr->a = e[n], pr->b = param.at(t.via), pr->dst = projRaw;
        Op* d = op(feedback, OpKind::ActDeriv);
        d->dst = deriv, d->a = pre[i], d->n = Elems(i + 1), d->act = spec.states[i + 1].act;
        Op* m = op(feedback, OpKind::Mul);
        m->dst = proj[i], m->a = projRaw, m->b = deriv, m->n = Elems(i + 1);
        guardFrom(feedback, from, fl);
        if (t.sum)
          continue;
        const size_t applyFrom = feedback.size();
        if (!t.decay.empty())
        {
          Op* sc = op(feedback, OpKind::Scale);
          sc->dst = param.at(ed.W), sc->n = paramSize.at(ed.W), sc->scalar = Scalar(t.decay);
          sc->c0 = 1.0f, sc->c1 = -1.0f, sc->guard2 = Scalar(t.decay);
        }
        Op* mm = op(feedback, OpKind::MatMul);
        mm->tA = true;
        mm->M = (int)Width(i + 1), mm->N = (int)Width(i), mm->K = B;
        mm->a = proj[i], mm->b = z[i], mm->dst = gradW;
        Op* ax = op(feedback, OpKind::Axpy);
        ax->dst = param.at(ed.W), ax->a = gradW, ax->n = paramSize.at(ed.W), ax->scalar = fl;
        ax->c0 = 0.0f, ax->c1 = 1.0f / B;
        guardFrom(feedback, applyFrom, fl);
      }
  }

  for (int i = 1; i < n && !spec.weightRules.empty(); ++i)
    forward(update, i, false);
  for (int i = 0; i < n && !spec.weightRules.empty(); ++i)
  {
    const EdgeSpec& ed = spec.edges[i];
    const WeightRule& rule = *ruleOf[i];
    const size_t nW = paramSize.at(ed.W), nB = paramSize.at(ed.b);
    const float* lr = Scalar(rule.opt.lr);
    const float* decay = Scalar(rule.opt.decay);
    float* deriv = Temp(Elems(i + 1));
    float* local = Temp(Elems(i + 1));
    float* gradW = Temp(nW);
    float* gradB = Temp(Width(i + 1));

    Op* d = op(update, OpKind::ActDeriv);
    d->dst = deriv, d->a = pre[i], d->n = Elems(i + 1), d->act = spec.states[i + 1].act;
    Op* m = op(update, OpKind::Mul);
    m->dst = local, m->a = e[i + 1], m->b = deriv, m->n = Elems(i + 1);
    for (const ErrorTerm& t : rule.error)
      if (t.feedback && t.sum)
      {
        Op* ad = op(update, OpKind::Axpy);
        ad->dst = local, ad->a = proj[i], ad->n = Elems(i + 1), ad->c0 = 1.0f;
      }

    auto psiUpdate = [&]()
    {
      for (size_t r = 0; r < spec.psiRules.size(); ++r)
      {
        const PsiRule& pr = spec.psiRules[r];
        if (pr.state != i)
          continue;
        const size_t nP = paramSize.at(pr.param);
        if (pr.source != n || nP != Width(i) * Width(n))
          throw std::invalid_argument("GraphModel: a Psi rule needs the terminal as its source and a [width, terminal] param");
        const float* rate = Scalar(pr.opt.lr);
        const bool sgd = pr.opt.kind == OptKind::SGD;
        float* gradPsi = sgd ? nullptr : Temp(nP);
        if (!sgd)
          op(update, OpKind::IncCounter)->counter = &counters[n + r];
        Op* mm = op(update, OpKind::MatMul);
        mm->tA = true;
        mm->M = (int)Width(i), mm->N = (int)Width(n), mm->K = B;
        mm->a = z[i], mm->b = e[n];
        if (sgd)
        {
          mm->dst = param.at(pr.param), mm->beta = 1.0f, mm->scalar = rate, mm->c0 = 0.0f,
          mm->c1 = 1.0f / B;
          continue;
        }
        mm->dst = gradPsi, mm->c0 = -1.0f;
        const bool decoupledPsi = pr.opt.kind == OptKind::ADAMW;
        const float* psiDecay = Scalar(pr.opt.decay);
        if (decoupledPsi && !psiDecay)
          throw std::invalid_argument("GraphModel: adamw needs a decay scalar");
        Op* st = op(update, decoupledPsi ? OpKind::AdamW : OpKind::Adam);
        st->dst = param.at(pr.param), st->a = gradPsi, st->b = mPsi[r], st->c = vPsi[r], st->n = nP;
        st->counter = &counters[n + r], st->scalar = rate, st->decay = psiDecay;
      }
    };

    auto gradients = [&](float alpha)
    {
      Op* mm = op(update, OpKind::MatMul);
      mm->tA = true;
      mm->M = (int)Width(i + 1), mm->N = (int)Width(i), mm->K = B;
      mm->a = local, mm->b = z[i], mm->dst = gradW, mm->c0 = alpha;
      Op* sr = op(update, OpKind::SumRows);
      sr->dst = gradB, sr->a = local, sr->M = B, sr->N = (int)Width(i + 1);
    };

    if (rule.opt.kind == OptKind::SGD)
    {
      if (decay)
      {
        Op* sc = op(update, OpKind::Scale);
        sc->dst = param.at(ed.W), sc->n = nW, sc->scalar = decay, sc->c0 = 1.0f, sc->c1 = -1.0f;
        sc->guard = decay;
      }
      gradients(1.0f);
      Op* aw = op(update, OpKind::Axpy);
      aw->dst = param.at(ed.W), aw->a = gradW, aw->n = nW, aw->scalar = lr, aw->c0 = 0.0f,
      aw->c1 = 1.0f / B;
      Op* ab = op(update, OpKind::Axpy);
      ab->dst = param.at(ed.b), ab->a = gradB, ab->n = nB, ab->scalar = lr, ab->c0 = 0.0f,
      ab->c1 = 1.0f / B;
      psiUpdate();
      continue;
    }

    op(update, OpKind::IncCounter)->counter = &counters[i];
    gradients(-1.0f);
    Op* neg = op(update, OpKind::Scale);
    neg->dst = gradB, neg->n = nB, neg->c0 = -1.0f;
    const bool decoupled = rule.opt.kind == OptKind::ADAMW;
    Op* aw = op(update, decoupled ? OpKind::AdamW : OpKind::Adam);
    aw->dst = param.at(ed.W), aw->a = gradW, aw->b = mW[i], aw->c = vW[i], aw->n = nW;
    aw->counter = &counters[i], aw->scalar = lr, aw->decay = decay;
    Op* ab = op(update, OpKind::Adam);
    ab->dst = param.at(ed.b), ab->a = gradB, ab->b = mB[i], ab->c = vB[i], ab->n = nB;
    ab->counter = &counters[i], ab->scalar = lr;
    if (decoupled && !decay)
      throw std::invalid_argument("GraphModel: adamw needs a decay scalar");
    psiUpdate();
  }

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

GraphModel::GraphModel(const GraphSpec& spec, size_t batchSize)
    : impl(std::make_unique<Impl>())
{
  Impl& m = *impl;
  m.batch = batchSize;
  m.spec = spec;
  m.scalars = spec.scalars;
  m.Validate();

  m.Layout();
  m.Compile();
  m.Plan();

  const size_t total = m.persistentElems + m.tempPlannedElems;
  m.arena = m.backend.Allocate(total);
  if (m.arena == nullptr)
    throw std::runtime_error("GraphModel: arena allocation failed");
  m.backend.Zero(m.arena, total);

  for (auto* program : m.Programs())
    for (Op& o : *program)
      o.dst = m.Remap(o.dst), o.a = m.Remap(o.a), o.b = m.Remap(o.b), o.c = m.Remap(o.c);
  for (auto* v : {&m.z, &m.e, &m.mu, &m.pre, &m.mW, &m.vW, &m.mB, &m.vB, &m.proj, &m.mPsi, &m.vPsi})
    for (float*& p : *v)
      p = m.Remap(p);
  for (auto& [name, p] : m.param)
    p = m.Remap(p);
}

GraphModel::~GraphModel()
{
  impl->backend.Free(impl->arena);
}

void GraphModel::SetScalar(const std::string& name, float value)
{
  impl->scalars.at(name) = value;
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
  impl->backend.CopyFromHost(impl->param.at(name), src, n);
}

void GraphModel::GetParam(const std::string& name, float* dst, size_t n) const
{
  if (n != ParamSize(name))
    throw std::invalid_argument("GetParam " + name + ": wrong element count");
  impl->backend.CopyToHost(dst, impl->param.at(name), n);
}

void GraphModel::Predict(const float* x, float* out)
{
  Impl& m = *impl;
  const int last = (int)m.spec.edges.size();
  DenormalGuard denormals;
  DynamicThread((int)m.batch);

  m.backend.CopyFromHost(m.z.front(), x, m.Elems(0));
  Run(m.backend, m.project, true);
  m.backend.CopyToHost(out, m.mu[last - 1], m.Elems(last));
}

void GraphModel::TrainStep(const float* x, const float* y, int inferenceSteps)
{
  Impl& m = *impl;
  if (m.update.empty())
    throw std::logic_error("GraphModel: this spec has no weight rules, so it cannot train");
  const int last = (int)m.spec.edges.size();
  DenormalGuard denormals;
  DynamicThread((int)m.batch);

  m.backend.CopyFromHost(m.z.front(), x, m.Elems(0));
  m.backend.CopyFromHost(m.z[last], y, m.Elems(last));
  if (inferenceSteps < 1)
    Run(m.backend, m.reset, true);
  Run(m.backend, m.project, true);
  Run(m.backend, m.terminalError, true);
  for (int k = 0; k < inferenceSteps; ++k)
    Run(m.backend, m.settle, k == 0);
  Run(m.backend, m.feedback, true);
  Run(m.backend, m.update, true);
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
