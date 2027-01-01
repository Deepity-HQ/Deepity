#include "GraphBindings.h"

#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <deepity/graph/Lowering.h>

#include "BindingHelpers.h"

namespace nb = nanobind;

namespace
{
using namespace Deep::graph;

/// A buffer the plan will place. Python holds it and passes it back; it can't be read or written from Python.
struct Buf
{
  float* p = nullptr;
};

/// A step counter a trainable model file saves.
struct CounterRef
{
  int* p = nullptr;
};

const std::map<std::string, OpKind>& OpKinds()
{
  static const std::map<std::string, OpKind> kinds{
      {"zero", OpKind::Zero},
      {"copy", OpKind::Copy},
      {"matmul", OpKind::MatMul},
      {"add_bias", OpKind::AddBias},
      {"act", OpKind::Act},
      {"act_deriv", OpKind::ActDeriv},
      {"act_deriv_mul", OpKind::ActDerivMul},
      {"mul", OpKind::Mul},
      {"axpy", OpKind::Axpy},
      {"scale", OpKind::Scale},
      {"error", OpKind::Error},
      {"error_ce", OpKind::ErrorCE},
      {"mul_broadcast", OpKind::MulBroadcast},
      {"precision_update", OpKind::PrecisionUpdate},
      {"sum_rows", OpKind::SumRows},
      {"inc_counter", OpKind::IncCounter},
      {"adam", OpKind::Adam},
      {"adamw", OpKind::AdamW},
      {"adam_outer", OpKind::AdamOuter},
      {"center_rows", OpKind::CenterRows}};
  return kinds;
}

OpKind KindOf(const std::string& name)
{
  auto it = OpKinds().find(name);
  if (it != OpKinds().end())
    return it->second;
  std::string known;
  for (const auto& [k, v] : OpKinds())
    known += (known.empty() ? "" : ", ") + k;
  throw std::invalid_argument("unknown op '" + name + "'. The ops are: " + known);
}

nb::dict OptDict(const OptSpec& o)
{
  nb::dict d;
  d["kind"] = o.kind, d["lr"] = o.lr, d["decay"] = o.decay;
  nb::dict args;
  for (const auto& [k, v] : o.args)
    args[k.c_str()] = v;
  d["args"] = args;
  return d;
}

/// Emits one op from keyword arguments. A scalar is named by the string a spec gives it.
void EmitFromKwargs(Builder& b, Phase phase, const std::string& kind, const nb::kwargs& kw)
{
  Op& op = b.Emit(phase, KindOf(kind));
  for (auto [key, value] : kw)
  {
    const std::string k = nb::cast<std::string>(key);
    auto buf = [&] { return nb::cast<Buf>(value).p; };
    if (k == "dst")
      op.dst = buf();
    else if (k == "a")
      op.a = buf();
    else if (k == "b")
      op.b = buf();
    else if (k == "c")
      op.c = buf();
    else if (k == "d")
      op.d = buf();
    else if (k == "n")
      op.n = nb::cast<size_t>(value);
    else if (k == "M")
      op.M = nb::cast<int>(value);
    else if (k == "N")
      op.N = nb::cast<int>(value);
    else if (k == "K")
      op.K = nb::cast<int>(value);
    else if (k == "tA")
      op.tA = nb::cast<bool>(value);
    else if (k == "tB")
      op.tB = nb::cast<bool>(value);
    else if (k == "beta")
      op.beta = nb::cast<float>(value);
    else if (k == "c0")
      op.c0 = nb::cast<float>(value);
    else if (k == "c1")
      op.c1 = nb::cast<float>(value);
    else if (k == "act")
      op.act = resolveActEnum(nb::cast<std::string>(value));
    else if (k == "scalar")
      op.scalar = b.Scalar(nb::cast<std::string>(value));
    else if (k == "scalar_device")
      op.scalarDev = b.ScalarDevice(nb::cast<std::string>(value));
    else if (k == "guard")
      op.guard = b.Scalar(nb::cast<std::string>(value));
    else if (k == "decay")
      op.decay = b.Scalar(nb::cast<std::string>(value));
    else if (k == "counter")
      op.counter = nb::cast<CounterRef>(value).p;
    else if (k == "skip_first")
      op.skipFirst = nb::cast<bool>(value);
    else
      throw std::invalid_argument("emit: unknown field '" + k + "'");
  }
}

// A hook holds its Python function until the interpreter exits, where ReleaseHooks() lets go of every one.
std::vector<nb::object*>& Hooks()
{
  static std::vector<nb::object*> hooks;
  return hooks;
}

nb::object* Keep(nb::object fn)
{
  Hooks().push_back(new nb::object(std::move(fn)));
  return Hooks().back();
}

void ReleaseHooks()
{
  for (nb::object* f : Hooks())
    f->reset();
}

Phase PhaseOf(const nb::object& o)
{
  return nb::cast<Phase>(o);
}
} // namespace

void bind_graph_extension(nb::module_& m)
{
  nb::module_::import_("atexit").attr("register")(nb::cpp_function(&ReleaseHooks));

  nb::enum_<Phase>(m, "Phase")
      .value("reset", Phase::Reset)
      .value("project", Phase::Project)
      .value("terminal_error", Phase::TerminalError)
      .value("settle", Phase::Settle)
      .value("feedback", Phase::Feedback)
      .value("update", Phase::Update)
      .value("seat", Phase::Seat)
      .value("periodic", Phase::Periodic);

  nb::class_<Buf>(m, "Buffer");
  nb::class_<CounterRef>(m, "Counter");

  nb::class_<Gradient>(m, "Gradient")
      .def_rw("sum_rows", &Gradient::sumRows)
      .def_rw("trans_a", &Gradient::tA)
      .def_rw("M", &Gradient::M)
      .def_rw("N", &Gradient::N)
      .def_rw("K", &Gradient::K)
      .def_rw("rows", &Gradient::rows)
      .def_rw("cols", &Gradient::cols)
      .def_prop_ro("a", [](const Gradient& g) { return Buf{g.a}; })
      .def_prop_ro("b", [](const Gradient& g) { return Buf{g.b}; });

  nb::class_<StepParam>(m, "StepParam")
      .def_ro("name", &StepParam::name)
      .def_ro("n", &StepParam::n)
      .def_ro("decays", &StepParam::decays)
      .def_ro("fuse", &StepParam::fuse)
      .def_prop_ro("ptr", [](const StepParam& p) { return Buf{p.ptr}; })
      .def_prop_ro("grad", [](const StepParam& p) { return p.grad; });

  nb::class_<Builder>(m, "Builder")
      .def("emit", &EmitFromKwargs, nb::arg("phase"), nb::arg("op"), nb::arg("kwargs"))
      .def("mark", &Builder::Mark)
      .def("begin_job", &Builder::BeginJob)
      .def("guard", [](Builder& b, Phase phase, size_t from, const std::string& scalar) { b.Guard(phase, from, b.Scalar(scalar)); })
      .def("forward", &Builder::Forward, nb::arg("phase"), nb::arg("state"), nb::arg("skip_first") = false)
      .def("terminal_error", &Builder::TerminalError)
      .def("emit_error", &Builder::EmitError)
      .def("temp", [](Builder& b, size_t n) { return Buf{b.Temp(n)}; })
      .def("persistent", [](Builder& b, size_t n) { return Buf{b.Persistent(n)}; })
      .def("slot", [](Builder& b, const std::string& name, size_t n, float init) { return Buf{b.Slot(name, n, init)}; },
           nb::arg("name"), nb::arg("elems"), nb::arg("init") = 0.0f)
      .def("counter", [](Builder& b, const std::string& name) { return CounterRef{b.Counter(name)}; })
      .def("identity", [](Builder& b, int n) { return Buf{b.Identity(n)}; })
      .def("batch", &Builder::Batch)
      .def("terminal", &Builder::Terminal)
      .def("width", &Builder::Width)
      .def("elems", &Builder::Elems)
      .def("state", [](Builder& b, int s) { return Buf{b.State(s)}; })
      .def("error", [](Builder& b, int s) { return Buf{b.Error(s)}; })
      .def("pre", [](Builder& b, int s) { return Buf{b.Pre(s)}; })
      .def("mu", [](Builder& b, int s) { return Buf{b.Mu(s)}; })
      .def("param", [](Builder& b, const std::string& name) { return Buf{b.Param(name)}; })
      .def("param_elems", &Builder::ParamElems)
      .def("order", &Builder::Order)
      .def("out_edges", &Builder::OutEdges)
      .def("cached", &Builder::Cached)
      .def("supports_adam_outer", &Builder::SupportsAdamOuterProduct)
      .def("error_times_derivative",
           [](Builder& b, Phase phase, int state, const Buf& err, const Buf& dst) { b.ErrorTimesDerivative(phase, state, err.p, dst.p); })
      .def("emit_gradient",
           [](Builder& b, Phase phase, const Gradient& g, const Buf& dst, float alpha) { EmitGradient(b, phase, g, dst.p, alpha); })
      .def("states",
           [](Builder& b)
           {
             nb::list out;
             for (const StateSpec& s : b.Spec().states)
             {
               nb::dict d;
               d["name"] = s.name, d["width"] = s.width;
               out.append(d);
             }
             return out;
           })
      .def("edges",
           [](Builder& b)
           {
             nb::list out;
             for (const EdgeSpec& e : b.Spec().edges)
             {
               nb::dict d;
               d["src"] = e.src, d["dst"] = e.dst, d["W"] = e.W, d["b"] = e.b, d["residual"] = e.residual;
               out.append(d);
             }
             return out;
           });

  m.def("register_optimizer",
        [](const std::string& name, nb::object fn)
        {
          nb::object* f = Keep(std::move(fn));
          Registry::Instance().RegisterOptimizer(
              name, {[f](Builder& b, Phase phase, const OptSpec& opt, std::vector<StepParam>& params)
                     { (*f)(nb::cast(&b, nb::rv_policy::reference), phase, OptDict(opt), nb::cast(params, nb::rv_policy::reference)); }});
        },
        nb::arg("name"), nb::arg("lower"),
        "lower(builder, phase, opt, params) appends the ops that step each StepParam.");

  m.def("register_periodic",
        [](const std::string& name, nb::object fn)
        {
          nb::object* f = Keep(std::move(fn));
          Registry::Instance().RegisterPeriodic(
              name, {[f](Builder& b, const PeriodicSpec& job)
                     {
                       nb::dict d;
                       d["every"] = job.every, d["kind"] = job.kind, d["rate"] = job.rate, d["params"] = job.params;
                       (*f)(nb::cast(&b, nb::rv_policy::reference), d);
                     }});
        },
        nb::arg("name"), nb::arg("lower"), "lower(builder, job) appends the ops of a job that runs every N train steps.");

  m.def("register_settle",
        [](const std::string& name, nb::object fn, bool updatesInside, bool fullReset)
        {
          nb::object* f = Keep(std::move(fn));
          Registry::Instance().RegisterSettle(
              name, {[f](Builder& b) { (*f)(nb::cast(&b, nb::rv_policy::reference)); }, updatesInside, fullReset});
        },
        nb::arg("name"), nb::arg("lower"), nb::arg("updates_inside") = false, nb::arg("full_reset") = false,
        "lower(builder) appends one settling iteration.");

  m.def("register_precision",
        [](const std::string& name, nb::object error, nb::object update)
        {
          nb::object* e = Keep(std::move(error));
          nb::object* u = Keep(std::move(update));
          Registry::Instance().RegisterPrecision(
              name, {[e](Builder& b, Phase phase, int state) { (*e)(nb::cast(&b, nb::rv_policy::reference), phase, state); },
                     [u](Builder& b, int state, bool reweight) { (*u)(nb::cast(&b, nb::rv_policy::reference), state, reweight); }});
        },
        nb::arg("name"), nb::arg("error"), nb::arg("update"),
        "error(builder, phase, state) emits the weighted error, update(builder, state, reweight) the learning step.");
}
