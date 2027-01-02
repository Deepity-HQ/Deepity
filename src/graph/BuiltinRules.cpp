#include <deepity/graph/Lowering.h>
#include <map>
#include <stdexcept>

namespace Deep::graph
{

namespace
{
void LowerSgd(Builder& b, Phase phase, const OptSpec& opt, std::vector<StepParam>& params)
{
  const float* lr = b.Scalar(opt.lr);
  const float* decay = b.Scalar(opt.decay);
  const float perSample = 1.0f / (float)b.Batch();
  for (StepParam& q : params)
  {
    if (q.decays && decay)
    {
      Op& sc = b.Emit(phase, OpKind::Scale);
      sc.dst = q.ptr, sc.n = q.n, sc.scalar = decay, sc.c0 = 1.0f, sc.c1 = -1.0f, sc.guard = decay;
    }
    if (q.fuse && !q.grad.sumRows)
    {
      Op& fused = b.Emit(phase, OpKind::MatMul);
      fused.tA = q.grad.tA, fused.M = q.grad.M, fused.N = q.grad.N, fused.K = q.grad.K;
      fused.a = q.grad.a, fused.b = q.grad.b, fused.dst = q.ptr, fused.beta = 1.0f;
      fused.scalar = lr, fused.c0 = 0.0f, fused.c1 = perSample * q.grad.scale;
      continue;
    }
    float* g = b.Temp(q.n);
    EmitGradient(b, phase, q.grad, g, 1.0f);
    Op& ax = b.Emit(phase, OpKind::Axpy);
    ax.dst = q.ptr, ax.a = g, ax.n = q.n, ax.scalar = lr, ax.c0 = 0.0f, ax.c1 = perSample;
  }
}

void LowerAdam(Builder& b, Phase phase, const OptSpec& opt, std::vector<StepParam>& params)
{
  const float* lr = b.Scalar(opt.lr);
  const float* decay = b.Scalar(opt.decay);
  const bool decoupled = opt.kind == "adamw";
  if (decoupled && !decay)
    throw std::invalid_argument("GraphModel: adamw needs a decay scalar");
  int* counter = b.Counter("opt/" + params.front().name + ".t");
  b.Emit(phase, OpKind::IncCounter).counter = counter;
  for (StepParam& q : params)
  {
    float* m = b.Slot("opt/" + q.name + ".m", q.n);
    float* v = b.Slot("opt/" + q.name + ".v", q.n);
    if (!q.grad.sumRows && q.grad.K == 1 && b.SupportsAdamOuterProduct())
    {
      Op& st = b.Emit(phase, OpKind::AdamOuter);
      st.dst = q.ptr, st.a = q.grad.a, st.d = q.grad.b, st.b = m, st.c = v;
      st.M = q.grad.M, st.N = q.grad.N, st.c0 = -q.grad.scale;
      st.counter = counter, st.scalarDev = b.ScalarDevice(opt.lr);
      st.decay = decoupled && q.decays ? decay : nullptr;
      continue;
    }
    float* g = b.Temp(q.n);
    EmitGradient(b, phase, q.grad, g, -1.0f);
    Op& st = b.Emit(phase, decoupled && q.decays ? OpKind::AdamW : OpKind::Adam);
    st.dst = q.ptr, st.a = g, st.b = m, st.c = v, st.n = q.n;
    st.counter = counter, st.scalar = lr, st.scalarDev = b.ScalarDevice(opt.lr), st.decay = decay;
  }
}

const float* FeedbackGuard(Builder& b, const ErrorTerm& t)
{
  return t.apply == "sum" ? nullptr : b.Scalar(t.lr);
}

void LowerFeedback(Builder& b, const TermContext& ctx)
{
  const ErrorTerm& t = ctx.term;
  const int n = b.Terminal();
  const EdgeSpec& ed = b.Spec().edges[ctx.edge];
  const int dst = ed.dst, src = ed.src;
  if (ed.temporal || dst >= n || t.source != n || !b.Spec().params.count(t.via) ||
      b.ParamElems(t.via) != b.Width(dst) * b.Width(n))
    throw std::invalid_argument(
        "GraphModel: a feedback term needs the terminal as its source, a hidden destination and a "
        "[width, terminal] param");
  const bool sum = t.apply == "sum";
  if (!sum && t.apply != "sgd")
    throw std::invalid_argument("GraphModel: feedback apply must be 'sgd' or 'sum'");
  const float* fl = FeedbackGuard(b, t);
  const int B = b.Batch();

  float* projRaw = b.Temp(b.Elems(dst));
  float* proj = b.Temp(b.Elems(dst));
  float* gradW = sum ? nullptr : b.Temp(b.ParamElems(ed.W));
  b.Shared("proj" + std::to_string(ctx.edge)) = proj;

  const size_t from = b.Mark(Phase::Feedback);
  Op& pr = b.Emit(Phase::Feedback, OpKind::MatMul);
  pr.tB = true;
  pr.M = B, pr.N = (int)b.Width(dst), pr.K = (int)b.Width(n);
  pr.a = b.Error(n), pr.b = b.Param(t.via), pr.dst = projRaw;
  b.ErrorTimesDerivative(Phase::Feedback, dst, projRaw, proj);
  b.Guard(Phase::Feedback, from, fl);
  if (sum)
    return;

  const size_t applyFrom = b.Mark(Phase::Feedback);
  if (!t.decay.empty())
  {
    Op& sc = b.Emit(Phase::Feedback, OpKind::Scale);
    sc.dst = b.Param(ed.W), sc.n = b.ParamElems(ed.W), sc.scalar = b.Scalar(t.decay);
    sc.c0 = 1.0f, sc.c1 = -1.0f, sc.guard2 = b.Scalar(t.decay);
  }
  Op& mm = b.Emit(Phase::Feedback, OpKind::MatMul);
  mm.tA = true;
  mm.M = (int)b.Width(dst), mm.N = (int)b.Width(src), mm.K = B;
  mm.a = proj, mm.b = b.State(src), mm.dst = gradW;
  Op& ax = b.Emit(Phase::Feedback, OpKind::Axpy);
  ax.dst = b.Param(ed.W), ax.a = gradW, ax.n = b.ParamElems(ed.W), ax.scalar = fl;
  ax.c0 = 0.0f, ax.c1 = ed.scale / B;
  b.Guard(Phase::Feedback, applyFrom, fl);
}

void ContributeFeedback(Builder& b, const TermContext& ctx, float* local)
{
  if (ctx.term.apply != "sum")
    return;
  Op& ad = b.Emit(Phase::Update, OpKind::Axpy);
  ad.dst = local, ad.a = b.Shared("proj" + std::to_string(ctx.edge)), ad.n = b.Elems(b.Spec().edges[ctx.edge].dst);
  ad.c0 = 1.0f;
}

void LowerHebbian(Builder& b, const PsiRule& rule, int state)
{
  const int n = b.Terminal();
  const size_t nP = b.ParamElems(rule.param);
  if (rule.source != n || nP != b.Width(state) * b.Width(n))
    throw std::invalid_argument(
        "GraphModel: a Psi rule needs the terminal as its source and a [width, terminal] param");
  StepParam p;
  p.name = rule.param, p.ptr = b.Param(rule.param), p.n = nP, p.decays = true, p.fuse = true;
  p.grad.tA = true;
  p.grad.M = (int)b.Width(state), p.grad.N = (int)b.Width(n), p.grad.K = b.Batch();
  p.grad.a = b.State(state), p.grad.b = b.Error(n), p.grad.scale = rule.scale;
  std::vector<StepParam> params{p};
  Registry::Instance().Optimizer(rule.opt.kind).lower(b, Phase::Update, rule.opt, params);
}

void EmitChain(Builder& b, Phase phase, const PsiRule& rule, int state, const float* rate)
{
  const size_t nP = b.ParamElems(rule.param);
  const int term = (int)b.Width(b.Terminal());
  const int rows = (int)b.Width(state);
  if (!b.Spec().params.count(rule.of) || nP != (size_t)rows * term)
    throw std::invalid_argument("GraphModel: a chain Psi needs a W param and a [width, terminal] param");
  float* psi = b.Param(rule.param);
  const int next = (int)(b.ParamElems(rule.of) / rows);

  auto coef = [&](Op& op, float own, float eta)
  {
    op.scalar = rate, op.c0 = rate ? own : own + eta, op.c1 = rate ? eta : 0.0f;
  };
  Op& keep = b.Emit(phase, OpKind::Scale);
  keep.dst = psi, keep.n = nP;
  coef(keep, 1.0f, -1.0f);
  if (rule.above.empty())
  {
    Op& pull = b.Emit(phase, OpKind::MatMul);
    pull.tA = true, pull.M = rows, pull.N = next, pull.K = next, pull.beta = 1.0f;
    pull.a = b.Param(rule.of), pull.b = b.Identity(next), pull.dst = psi;
    coef(pull, 0.0f, 1.0f);
    return;
  }
  Op& pull = b.Emit(phase, OpKind::MatMul);
  pull.tA = true, pull.M = rows, pull.N = term, pull.K = next, pull.beta = 1.0f;
  pull.a = b.Param(rule.of), pull.b = b.Param(rule.above), pull.dst = psi;
  coef(pull, 0.0f, 1.0f);
}

void ChainFeedback(Builder& b, const PsiRule& rule, int state)
{
  EmitChain(b, Phase::Feedback, rule, state, b.Scalar(rule.rate));
}

void ChainSeat(Builder& b, const PsiRule& rule, int state)
{
  EmitChain(b, Phase::Seat, rule, state, nullptr);
}

void LowerCenterRows(Builder& b, const PeriodicSpec& job)
{
  for (const std::string& name : job.params)
  {
    const auto shape = b.Spec().params.at(name);
    if (shape.size() < 2)
      throw std::invalid_argument("GraphModel: centering needs a param with rows and columns, got " + name);
    Op& c = b.Emit(Phase::Periodic, OpKind::CenterRows);
    c.dst = b.Param(name), c.M = (int)shape[0], c.N = (int)(b.ParamElems(name) / shape[0]);
  }
}

void LowerOrthogonality(Builder& b, const PeriodicSpec& job)
{
  const float* rate = b.Scalar(job.rate);
  for (const std::string& name : job.params)
  {
    const auto shape = b.Spec().params.at(name);
    if (shape.size() != 2)
      throw std::invalid_argument("GraphModel: orthogonality needs a 2D param, got " + name);
    const int r = (int)shape[0], c = (int)shape[1];
    const bool tall = r >= c;
    const int k = tall ? c : r;
    float* gram = b.Temp((size_t)k * k);
    float* prod = b.Temp((size_t)r * c);
    float* w = b.Param(name);

    Op& g = b.Emit(Phase::Periodic, OpKind::MatMul);
    g.tA = tall, g.tB = !tall, g.M = k, g.N = k, g.K = tall ? r : c;
    g.a = w, g.b = w, g.dst = gram;
    Op& p = b.Emit(Phase::Periodic, OpKind::MatMul);
    p.tA = false, p.M = r, p.N = c, p.K = k;
    p.a = tall ? w : gram, p.b = tall ? gram : w, p.dst = prod;
    Op& keep = b.Emit(Phase::Periodic, OpKind::Scale);
    keep.dst = w, keep.n = (size_t)r * c, keep.scalar = rate, keep.c0 = 1.0f, keep.c1 = 4.0f;
    Op& pull = b.Emit(Phase::Periodic, OpKind::Axpy);
    pull.dst = w, pull.a = prod, pull.n = (size_t)r * c, pull.scalar = rate, pull.c0 = 0.0f, pull.c1 = -4.0f;
  }
}

struct PrecisionBuffers
{
  float *p, *logP, *raw;
};

PrecisionBuffers PrecisionOf(Builder& b, int s)
{
  const std::string& name = b.Spec().states[s].name;
  float*& p = b.Shared("precision/p/" + name);
  float*& logP = b.Shared("precision/logp/" + name);
  float*& raw = b.Shared("precision/raw/" + name);
  if (!p)
  {
    p = b.Slot("precision/" + name + ".p", b.Width(s), 1.0f);
    logP = b.Slot("precision/" + name + ".logp", b.Width(s));
    raw = b.Persistent(b.Elems(s));
    Op& clear = b.Emit(Phase::Reset, OpKind::Zero);
    clear.dst = raw, clear.n = b.Elems(s);
  }
  return {p, logP, raw};
}

void Weigh(Builder& b, Phase phase, int s, const PrecisionBuffers& pb)
{
  Op& w = b.Emit(phase, OpKind::MulBroadcast);
  w.dst = b.Error(s), w.a = pb.raw, w.b = pb.p, w.M = b.Batch(), w.N = (int)b.Width(s), w.n = b.Elems(s);
}

void LowerDiagonalError(Builder& b, Phase phase, int s)
{
  const PrecisionBuffers pb = PrecisionOf(b, s);
  Op& er = b.Emit(phase, OpKind::Error);
  er.dst = pb.raw, er.a = b.State(s), er.b = b.Mu(s), er.n = b.Elems(s);
  Weigh(b, phase, s, pb);
}

void LowerDiagonalUpdate(Builder& b, int s, bool reweight)
{
  const PrecisionBuffers pb = PrecisionOf(b, s);
  Op& up = b.Emit(Phase::Update, OpKind::PrecisionUpdate);
  up.dst = pb.p, up.b = pb.logP, up.a = pb.raw, up.M = b.Batch(), up.N = (int)b.Width(s);
  up.scalar = b.Scalar(b.Spec().states[s].precision.rate), up.c0 = 0.0f, up.c1 = 1.0f;
  if (reweight)
    Weigh(b, Phase::Update, s, pb);
}

void LowerSettle(Builder& b, bool ipc)
{
  const int n = b.Terminal();
  const GraphSpec& spec = b.Spec();
  const bool recompute = spec.compat.feedbackBeforeSettle && !spec.weightRules.empty();
  for (int s : b.Order())
    if (ipc || !b.Cached(s))
      b.Forward(Phase::Settle, s, !recompute);
  for (int s : b.Order())
    if (s < n)
      b.EmitError(Phase::Settle, s);
  b.TerminalError(Phase::Settle);

  std::map<int, float*> local;
  for (int d : b.Order())
  {
    bool needed = false;
    for (int i = 0; i < (int)spec.edges.size() && !needed; ++i)
      needed = !spec.edges[i].temporal && spec.edges[i].dst == d && spec.edges[i].src != 0;
    if (!needed)
      continue;
    if (b.ErrorIsItsOwnGradient(d))
    {
      local[d] = b.Error(d);
      continue;
    }
    local[d] = b.Temp(b.LocalElems(d));
    b.ErrorTimesDerivative(Phase::Settle, d, b.Error(d), local[d]);
  }
  for (int s : b.Order())
  {
    if (s >= n)
      continue;
    float* scratch = b.Temp(b.Elems(s));
    bool firstTerm = true;
    for (int i : b.OutEdges(s))
    {
      const EdgeSpec& ed = spec.edges[i];
      if (ed.conv.inC > 0)
      {
        float* into = firstTerm ? scratch : b.Temp(b.Elems(s));
        Op& cv = b.Emit(Phase::Settle, OpKind::ConvBackData);
        cv.conv = GeometryOf(ed.conv), cv.M = b.Batch(), cv.a = local.at(ed.dst), cv.b = b.Param(ed.W);
        cv.dst = into, cv.c = b.Temp(cv.conv.Scratch((size_t)b.Batch()));
        if (!firstTerm)
        {
          Op& add = b.Emit(Phase::Settle, OpKind::Axpy);
          add.dst = scratch, add.a = into, add.n = b.Elems(s);
        }
        firstTerm = false;
        continue;
      }
      Op& mm = b.Emit(Phase::Settle, OpKind::MatMul);
      mm.M = b.Batch(), mm.N = (int)b.Width(s), mm.K = (int)b.Width(ed.dst), mm.beta = firstTerm ? 0.0f : 1.0f;
      mm.a = local.at(ed.dst), mm.b = b.Param(ed.back.empty() ? ed.W : ed.back), mm.dst = scratch, mm.c0 = ed.scale;
      firstTerm = false;
    }
    if (spec.states[s].beliefAct)
    {
      float* deriv = b.Temp(b.Elems(s));
      Op& d = b.Emit(Phase::Settle, OpKind::ActDeriv);
      d.dst = deriv, d.a = b.State(s), d.n = b.Elems(s), d.act = spec.states[s].act;
      Op& m = b.Emit(Phase::Settle, OpKind::Mul);
      m.dst = scratch, m.a = scratch, m.b = deriv, m.n = b.Elems(s);
    }
    Op& ax = b.Emit(Phase::Settle, OpKind::Axpy);
    ax.dst = scratch, ax.a = b.Error(s), ax.n = b.Elems(s), ax.c0 = -1.0f;
    const bool smooth = !spec.momentum.empty();
    for (int i : b.OutEdges(s))
      if (spec.edges[i].residual && !smooth)
      {
        Op& skip = b.Emit(Phase::Settle, OpKind::Axpy);
        skip.dst = scratch, skip.a = b.Error(spec.edges[i].dst), skip.n = b.Elems(s);
      }
    float* direction = scratch;
    if (smooth)
    {
      direction = b.Persistent(b.Elems(s));
      Op& clear = b.Emit(Phase::TerminalError, OpKind::Zero);
      clear.dst = direction, clear.n = b.Elems(s);
      Op& keep = b.Emit(Phase::Settle, OpKind::Scale);
      keep.dst = direction, keep.n = b.Elems(s), keep.scalar = b.Scalar(spec.momentum), keep.c0 = 0.0f, keep.c1 = 1.0f;
      Op& blend = b.Emit(Phase::Settle, OpKind::Axpy);
      blend.dst = direction, blend.a = scratch, blend.n = b.Elems(s), blend.scalar = keep.scalar, blend.c0 = 1.0f, blend.c1 = -1.0f;
    }
    Op& zu = b.Emit(Phase::Settle, OpKind::Axpy);
    zu.dst = b.State(s), zu.a = direction, zu.n = b.Elems(s), zu.scalar = b.Scalar("ir");
    zu.c0 = 0.0f, zu.c1 = 1.0f;
    if (smooth)
      for (int i : b.OutEdges(s))
        if (spec.edges[i].residual)
        {
          Op& skip = b.Emit(Phase::Settle, OpKind::Axpy);
          skip.dst = b.State(s), skip.a = b.Error(spec.edges[i].dst), skip.n = b.Elems(s), skip.scalar = zu.scalar;
          skip.c0 = 0.0f, skip.c1 = 1.0f;
        }
  }
}

void LowerEpc(Builder& b)
{
  const int n = b.Terminal();
  const GraphSpec& spec = b.Spec();
  const float* ir = b.Scalar("ir");
  for (int i = 0; i < (int)spec.edges.size(); ++i)
    if (spec.edges[i].src != i || spec.edges[i].dst != i + 1)
      throw std::invalid_argument("GraphModel: ePC needs a plain chain of predict edges");
  for (int k = 1; k < n; ++k)
  {
    Op& cp = b.Emit(Phase::Settle, OpKind::Copy);
    cp.dst = b.State(k), cp.a = b.Mu(k), cp.n = b.Elems(k);
    Op& ax = b.Emit(Phase::Settle, OpKind::Axpy);
    ax.dst = b.State(k), ax.a = b.Error(k), ax.n = b.Elems(k);
    b.Forward(Phase::Settle, k + 1, false);
  }
  b.TerminalError(Phase::Settle);

  float* above = b.Error(n);
  for (int k = n - 1; k >= 1; --k)
  {
    const float scale = k == n - 1 ? -1.0f : 1.0f;
    float* deriv = b.Temp(b.Elems(k + 1));
    float* grad = b.Temp(b.Elems(k + 1));
    float* adj = b.Temp(b.Elems(k));
    Op& d = b.Emit(Phase::Settle, OpKind::ActDeriv);
    d.dst = deriv, d.a = b.Pre(k + 1), d.n = b.Elems(k + 1), d.act = spec.states[k + 1].act;
    Op& m = b.Emit(Phase::Settle, OpKind::Mul);
    m.dst = grad, m.a = above, m.b = deriv, m.n = b.Elems(k + 1);
    Op& mm = b.Emit(Phase::Settle, OpKind::MatMul);
    mm.M = b.Batch(), mm.N = (int)b.Width(k), mm.K = (int)b.Width(k + 1);
    mm.a = grad, mm.b = b.Param(spec.edges[k].W), mm.dst = adj, mm.c0 = scale * spec.edges[k].scale;
    if (spec.edges[k].residual)
    {
      Op& skip = b.Emit(Phase::Settle, OpKind::Axpy);
      skip.dst = adj, skip.a = above, skip.n = b.Elems(k), skip.c0 = scale;
    }
    Op& keep = b.Emit(Phase::Settle, OpKind::Scale);
    keep.dst = b.Error(k), keep.n = b.Elems(k), keep.scalar = ir, keep.c0 = 1.0f, keep.c1 = -1.0f;
    Op& pull = b.Emit(Phase::Settle, OpKind::Axpy);
    pull.dst = b.Error(k), pull.a = adj, pull.n = b.Elems(k), pull.scalar = ir, pull.c0 = 0.0f, pull.c1 = -1.0f;
    above = adj;
  }
}
} // namespace

void LowerEnergy(Builder& b, Phase phase, float* out, float* ones)
{
  const GraphSpec& spec = b.Spec();
  const int n = b.Terminal();
  if (spec.settle == "epc")
    throw std::invalid_argument("GraphModel: the energy readout does not work with ePC, whose error buffers hold something else");
  if (spec.states[n].crossEntropy)
    throw std::invalid_argument("GraphModel: the energy readout does not cover a cross-entropy output yet");
  for (int s : b.Order())
    b.Forward(phase, s, false);
  Op& clear = b.Emit(phase, OpKind::Zero);
  clear.dst = out, clear.n = 1;
  auto dot = [&](const float* x, const float* y, size_t count, float weight)
  {
    Op& mm = b.Emit(phase, OpKind::MatMul);
    mm.tB = true, mm.M = 1, mm.N = 1, mm.K = (int)count, mm.beta = 1.0f;
    mm.a = const_cast<float*>(x), mm.b = const_cast<float*>(y), mm.dst = out, mm.c0 = weight;
  };
  for (int s = 1; s <= n; ++s)
  {
    const StateSpec& st = spec.states[s];
    if (!st.precision.kind.empty() && st.precision.kind != "diagonal")
      throw std::invalid_argument("GraphModel: the energy readout only knows the diagonal precision");
    float* raw = b.Temp(b.Elems(s));
    Op& er = b.Emit(phase, OpKind::Error);
    er.dst = raw, er.a = b.State(s), er.b = b.Mu(s), er.n = b.Elems(s), er.M = b.Batch(), er.N = (int)b.Width(s);
    if (st.precision.kind.empty())
    {
      dot(raw, raw, b.Elems(s), 0.5f);
      continue;
    }
    const PrecisionBuffers pb = PrecisionOf(b, s);
    float* weighted = b.Temp(b.Elems(s));
    Op& w = b.Emit(phase, OpKind::MulBroadcast);
    w.dst = weighted, w.a = raw, w.b = pb.p, w.M = b.Batch(), w.N = (int)b.Width(s), w.n = b.Elems(s);
    dot(weighted, raw, b.Elems(s), 0.5f);
    dot(pb.logP, ones, b.Width(s), -0.5f * (float)b.Batch());
  }
}

void RegisterBuiltinRules(Registry& r)
{
  r.RegisterOptimizer("sgd", {LowerSgd});
  r.RegisterOptimizer("adam", {LowerAdam});
  r.RegisterOptimizer("adamw", {LowerAdam});
  r.RegisterErrorTerm("local", {});
  r.RegisterErrorTerm("feedback", {FeedbackGuard, LowerFeedback, ContributeFeedback});
  r.RegisterSettle("plain", {[](Builder& b) { LowerSettle(b, false); }, false});
  r.RegisterSettle("epc", {LowerEpc, false, true});
  r.RegisterSettle("ipc", {[](Builder& b) { LowerSettle(b, true); }, true});
  r.RegisterPeriodic("orthogonality", {LowerOrthogonality});
  r.RegisterPeriodic("center_rows", {LowerCenterRows});
  r.RegisterPrecision("diagonal", {LowerDiagonalError, LowerDiagonalUpdate});
  r.RegisterPsiTarget("hebbian", {nullptr, LowerHebbian, nullptr, nullptr});
  r.RegisterPsiTarget("chain", {nullptr, nullptr, ChainFeedback, ChainSeat});
  r.RegisterPsiTarget("alias", {[](const PsiRule& rule) { return rule.of; }, nullptr, nullptr, nullptr});
}

} // namespace Deep::graph
