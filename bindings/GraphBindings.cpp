#include "GraphBindings.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <deepity/graph/GraphIO.h>
#include <deepity/graph/GraphModel.h>

#include "BindingHelpers.h"

namespace
{
using namespace Deep::graph;

Deep::DeviceType ParseDevice(const std::string& device)
{
  if (device == "cpu")
    return Deep::DeviceType::DEVICE_CPU;
  if (device == "cuda" || device == "gpu")
    return Deep::DeviceType::DEVICE_GPU;
  throw std::invalid_argument("device must be 'cpu' or 'cuda', got '" + device + "'");
}

bool Has(const nb::handle& d, const char* key)
{
  return nb::cast<nb::dict>(d).contains(key);
}

template <typename T> T Get(const nb::handle& d, const char* key)
{
  if (!Has(d, key))
    throw std::invalid_argument(std::string("GraphModel spec: missing key '") + key + "' in " + nb::cast<std::string>(nb::repr(d)).substr(0, 80));
  return nb::cast<T>(d[key]);
}

/// Rejects a key that is not in `allowed`, so a typo fails loudly instead of being ignored.
void CheckKeys(const nb::handle& d, const char* where, std::initializer_list<const char*> allowed)
{
  for (auto [k, v] : nb::cast<nb::dict>(d))
  {
    const std::string key = nb::cast<std::string>(k);
    bool known = false;
    for (const char* a : allowed)
      known |= key == a;
    if (known)
      continue;
    std::string list;
    for (const char* a : allowed)
      list += (list.empty() ? "" : ", ") + std::string(a);
    throw std::invalid_argument("GraphModel spec: unknown key '" + key + "' in " + where + " (allowed: " + list + ")");
  }
}

int StateIndex(const std::map<std::string, int>& index, const std::string& name, const std::string& where)
{
  auto it = index.find(name);
  if (it != index.end())
    return it->second;
  std::string list;
  for (const auto& [n, i] : index)
    list += (list.empty() ? "" : ", ") + n;
  throw std::invalid_argument("GraphModel spec: " + where + " names an unknown state '" + name + "' (states: " + list + ")");
}

Deep::ActivationType ParseAct(const std::string& act)
{
  if (act == "linear" || resolveActEnum(act) != Deep::ActivationType::LINEAR)
    return resolveActEnum(act);
  throw std::invalid_argument("GraphModel spec: unknown activation '" + act + "' (try linear, relu, tanh, sigmoid, gelu, hard_tanh)");
}

template <typename T> void CheckArray(const T& a, const char* name, size_t batch, size_t width)
{
  if (a.size() == batch * width)
    return;
  throw std::invalid_argument(std::string("GraphModel: ") + name + " has " + std::to_string(a.size()) + " elements, expected batch_size * width = " +
                              std::to_string(batch) + " * " + std::to_string(width));
}

OptSpec ParseOpt(const nb::handle& o)
{
  CheckKeys(o, "an optimizer", {"kind", "lr", "decay", "args"});
  OptSpec opt;
  opt.kind = Get<std::string>(o, "kind");
  opt.lr = Get<std::string>(o, "lr");
  if (Has(o, "decay"))
    opt.decay = Get<std::string>(o, "decay");
  if (Has(o, "args"))
    for (auto [k, v] : nb::cast<nb::dict>(o["args"]))
      opt.args[nb::cast<std::string>(k)] = nb::cast<std::string>(v);
  return opt;
}

GraphSpec ParseSpec(const nb::dict& d)
{
  GraphSpec spec;
  CheckKeys(d, "the spec", {"scalars", "states", "edges", "params", "rules", "periodic", "settle", "compat", "energy"});
  for (const char* required : {"scalars", "states", "edges", "params", "rules"})
    if (!d.contains(required))
      throw std::invalid_argument(std::string("GraphModel spec: missing key '") + required + "'");
  if (d.contains("settle"))
  {
    nb::handle s = d["settle"];
    CheckKeys(s, "settle", {"ipc", "epc", "momentum"});
    if (Has(s, "momentum"))
      spec.momentum = Get<std::string>(s, "momentum");
    const bool ipc = Has(s, "ipc") && nb::cast<bool>(s["ipc"]);
    const bool epc = Has(s, "epc") && nb::cast<bool>(s["epc"]);
    if (ipc && epc)
      throw std::invalid_argument("GraphModel: ipc and epc cannot both be on");
    spec.settle = ipc ? "ipc" : epc ? "epc" : "plain";
  }
  spec.energy = Has(d, "energy") && nb::cast<bool>(d["energy"]);
  if (d.contains("compat"))
  {
    nb::handle c = d["compat"];
    CheckKeys(c, "compat", {"feedback_before_settle", "stale_update", "zero_start", "fresh_errors", "stale_input_pre"});
    spec.compat.feedbackBeforeSettle = Has(c, "feedback_before_settle") && nb::cast<bool>(c["feedback_before_settle"]);
    spec.compat.staleUpdate = Has(c, "stale_update") && nb::cast<bool>(c["stale_update"]);
    spec.compat.zeroStart = Has(c, "zero_start") && nb::cast<bool>(c["zero_start"]);
    spec.compat.freshErrors = Has(c, "fresh_errors") && nb::cast<bool>(c["fresh_errors"]);
  }
  if (d.contains("periodic"))
    for (nb::handle j : nb::cast<nb::list>(d["periodic"]))
    {
      CheckKeys(j, "a periodic job", {"every", "kind", "rate", "params"});
      PeriodicSpec job;
      job.every = Get<int>(j, "every");
      job.kind = Get<std::string>(j, "kind");
      job.rate = Get<std::string>(j, "rate");
      job.params = nb::cast<std::vector<std::string>>(j["params"]);
      spec.periodic.push_back(job);
    }
  for (auto [k, v] : nb::cast<nb::dict>(d["scalars"]))
    spec.scalars[nb::cast<std::string>(k)] = nb::cast<float>(v);

  std::map<std::string, int> index;
  for (nb::handle s : nb::cast<nb::list>(d["states"]))
  {
    CheckKeys(s, "a state", {"name", "width", "role", "act", "loss", "precision", "pool", "belief_act"});
    StateSpec st;
    st.name = Get<std::string>(s, "name");
    st.width = Get<size_t>(s, "width");
    std::string role = Get<std::string>(s, "role");
    if (role != "input" && role != "hidden" && role != "terminal")
      throw std::invalid_argument("GraphModel spec: state " + st.name + " has role '" + role + "' (use input, hidden or terminal)");
    st.role = role == "input" ? Role::Input : role == "terminal" ? Role::Terminal : Role::Hidden;
    st.act = ParseAct(Get<std::string>(s, "act"));
    if (Has(s, "loss") && Get<std::string>(s, "loss") != "ce" && Get<std::string>(s, "loss") != "mse")
      throw std::invalid_argument("GraphModel spec: state " + st.name + " has loss '" + Get<std::string>(s, "loss") + "' (use mse or ce)");
    st.crossEntropy = Has(s, "loss") && Get<std::string>(s, "loss") == "ce";
    st.beliefAct = Has(s, "belief_act") && nb::cast<bool>(s["belief_act"]);
    if (Has(s, "precision"))
    {
      nb::handle pr = s["precision"];
      CheckKeys(pr, "a precision", {"kind", "rate", "order"});
      st.precision.kind = Get<std::string>(pr, "kind");
      st.precision.rate = Get<std::string>(pr, "rate");
      if (Has(pr, "order"))
        st.precision.order = Get<std::string>(pr, "order");
    }
    if (Has(s, "pool"))
    {
      nb::handle p = s["pool"];
      CheckKeys(p, "a pool", {"k_h", "k_w", "stride_h", "stride_w"});
      st.pool = {nb::cast<int>(p["k_h"]), nb::cast<int>(p["k_w"]), Has(p, "stride_h") ? nb::cast<int>(p["stride_h"]) : nb::cast<int>(p["k_h"]),
                 Has(p, "stride_w") ? nb::cast<int>(p["stride_w"]) : nb::cast<int>(p["k_w"])};
    }
    index[st.name] = (int)spec.states.size();
    spec.states.push_back(st);
  }
  for (nb::handle e : nb::cast<nb::list>(d["edges"]))
  {
    CheckKeys(e, "an edge", {"kind", "src", "dst", "W", "b", "residual", "conv", "scale", "back"});
    EdgeSpec ed;
    const std::string where = "edge " + std::to_string(spec.edges.size());
    ed.src = StateIndex(index, Get<std::string>(e, "src"), where);
    ed.dst = StateIndex(index, Get<std::string>(e, "dst"), where);
    if (Has(e, "kind") && Get<std::string>(e, "kind") != "predict" && Get<std::string>(e, "kind") != "temporal")
      throw std::invalid_argument("GraphModel spec: " + where + " has kind '" + Get<std::string>(e, "kind") + "' (use predict or temporal)");
    ed.W = Get<std::string>(e, "W");
    ed.residual = Has(e, "residual") && nb::cast<bool>(e["residual"]);
    if (Has(e, "scale"))
      ed.scale = nb::cast<float>(e["scale"]);
    if (Has(e, "back") && !e["back"].is_none())
      ed.back = Get<std::string>(e, "back");
    ed.temporal = Has(e, "kind") && Get<std::string>(e, "kind") == "temporal";
    if (Has(e, "conv"))
    {
      nb::handle c = e["conv"];
      CheckKeys(c, "a conv", {"in_c", "in_h", "in_w", "out_c", "k_h", "k_w", "stride_h", "stride_w", "pad_h", "pad_w"});
      auto at = [&](const char* key, int fallback) { return Has(c, key) ? nb::cast<int>(c[key]) : fallback; };
      ed.conv = {at("in_c", 0), at("in_h", 0), at("in_w", 0), at("out_c", 0), at("k_h", 0),
                 at("k_w", 0), at("stride_h", 1), at("stride_w", 1), at("pad_h", 0), at("pad_w", 0)};
    }
    if (Has(e, "b") && !e["b"].is_none())
      ed.b = Get<std::string>(e, "b");
    spec.edges.push_back(ed);
  }
  for (auto [k, v] : nb::cast<nb::dict>(d["params"]))
    spec.params[nb::cast<std::string>(k)] = nb::cast<std::vector<size_t>>(v);
  for (nb::handle r : nb::cast<nb::list>(d["rules"]))
  {
    if (Get<std::string>(r, "kind") != "weights" && Get<std::string>(r, "kind") != "psi")
      throw std::invalid_argument("GraphModel spec: a rule has kind '" + Get<std::string>(r, "kind") + "' (use weights or psi)");
    if (Get<std::string>(r, "kind") == "weights")
    {
      CheckKeys(r, "a weights rule", {"kind", "edge", "error", "opt"});
      WeightRule rule;
      rule.edge = Get<int>(r, "edge");
      rule.opt = ParseOpt(r["opt"]);
      for (nb::handle t : nb::cast<nb::list>(r["error"]))
      {
        CheckKeys(t, "an error term", {"kind", "via", "source", "apply", "lr", "decay"});
        ErrorTerm term;
        term.kind = Get<std::string>(t, "kind");
        if (term.kind == "feedback")
        {
          term.via = Get<std::string>(t, "via");
          term.source = StateIndex(index, Get<std::string>(t, "source"), "a feedback term");
          term.apply = Get<std::string>(t, "apply");
          if (Has(t, "lr"))
            term.lr = Get<std::string>(t, "lr");
          if (Has(t, "decay"))
            term.decay = Get<std::string>(t, "decay");
        }
        rule.error.push_back(term);
      }
      spec.weightRules.push_back(rule);
    }
    else
    {
      CheckKeys(r, "a psi rule", {"kind", "param", "state", "target", "opt", "scale"});
      CheckKeys(r["target"], "a psi target", {"kind", "source", "of", "rate", "above"});
      PsiRule rule;
      rule.param = Get<std::string>(r, "param");
      rule.state = StateIndex(index, Get<std::string>(r, "state"), "a psi rule");
      rule.target = Get<std::string>(r["target"], "kind");
      if (Has(r["target"], "source"))
        rule.source = StateIndex(index, Get<std::string>(r["target"], "source"), "a psi target");
      if (rule.target == "alias")
        rule.of = Get<std::string>(r["target"], "of");
      if (rule.target == "chain")
      {
        rule.of = Get<std::string>(r["target"], "of");
        rule.rate = Get<std::string>(r["target"], "rate");
        if (Has(r["target"], "above") && !r["target"]["above"].is_none())
          rule.above = Get<std::string>(r["target"], "above");
      }
      rule.opt = ParseOpt(r["opt"]);
      if (Has(r, "scale"))
        rule.scale = nb::cast<float>(r["scale"]);
      spec.psiRules.push_back(rule);
    }
  }
  return spec;
}
} // namespace

void bind_graph(nb::module_& m)
{
  nb::class_<Deep::graph::GraphModel>(m, "GraphModel",
      "A network described by a spec dict (states, edges, params, rules) and compiled once for a fixed batch size. "
      "See docs/graph-model.md for the spec format.")
      .def("__init__",
           [](Deep::graph::GraphModel* self, const nb::dict& spec, size_t batchSize, const std::string& device)
           { new (self) Deep::graph::GraphModel(ParseSpec(spec), batchSize, ParseDevice(device)); },
           nb::arg("spec"), nb::arg("batch_size"), nb::arg("device") = "cpu",
           "Compiles the spec. device is 'cpu' or 'cuda'. A malformed spec raises ValueError naming the problem.")
      .def("set_param",
           [](Deep::graph::GraphModel& g, const std::string& name, FloatArray a)
           { g.SetParam(name, a.data(), a.size()); },
           nb::arg("name"), nb::arg("values"), "Overwrites a parameter with a float32 array holding every element, in the spec's shape order.")
      .def("get_param",
           [](Deep::graph::GraphModel& g, const std::string& name)
           {
             std::vector<float> buf(g.ParamSize(name));
             g.GetParam(name, buf.data(), buf.size());
             return CopyToNewArray<float>(buf.data(), {buf.size()});
           },
           nb::arg("name"), "Returns a parameter as a flat float32 array.")
      .def("report",
           [](Deep::graph::GraphModel& g)
           {
             const auto& r = g.Report();
             nb::dict out;
             out["persistent_bytes"] = r.persistentBytes;
             out["temp_bytes"] = r.tempBytes;
             out["temp_bytes_unshared"] = r.tempBytesUnshared;
             nb::dict phases;
             for (const auto& p : r.phases)
             {
               nb::dict d;
               d["ops"] = p.ops;
               d["flops"] = p.flops;
               d["bytes_moved"] = p.bytesMoved;
               phases[p.name.c_str()] = d;
             }
             out["phases"] = phases;
             return out;
           },
           "Returns the compiled program's memory use and, per phase, its op count, flops and bytes moved.")
      .def("param_size", &Deep::graph::GraphModel::ParamSize, nb::arg("name"), "Element count of a parameter.")
      .def("set_scalar", &Deep::graph::GraphModel::SetScalar, nb::arg("name"), nb::arg("value"),
           "Changes a named scalar (a rate or decay) for later steps, also inside a captured CUDA graph.")
      .def("get_scalar", &Deep::graph::GraphModel::GetScalar, nb::arg("name"), "Reads a named scalar.")
      .def("train_step",
           [](Deep::graph::GraphModel& g, FloatArray x, FloatArray y, int steps)
           {
             CheckArray(x, "x", g.BatchSize(), g.InputWidth());
             CheckArray(y, "y", g.BatchSize(), g.OutputWidth());
             g.TrainStep(x.data(), y.data(), steps);
           },
           nb::arg("x"), nb::arg("y"), nb::arg("inference_steps") = 1,
           "One training step on a batch: x is [batch, input width], y is [batch, terminal width], float32. Settles for inference_steps steps, then updates the weights.")
      .def_prop_ro("input_width", &Deep::graph::GraphModel::InputWidth, "Width of the input state.")
      .def_prop_ro("output_width", &Deep::graph::GraphModel::OutputWidth, "Width of the terminal state.")
      .def_prop_ro("batch_size", &Deep::graph::GraphModel::BatchSize, "The batch size the model was compiled for.")
      .def("energy", &Deep::graph::GraphModel::Energy,
           "The energy of the last training step, measured on the errors the weights learned from. Needs the spec flag \"energy\"; reading it waits for the step to finish.")
      .def("seat", &Deep::graph::GraphModel::Seat, "Runs the seat phase, which carries the settled state into the next step of a stream.")
      .def("reset_stream", &Deep::graph::GraphModel::ResetStream, "Clears the state a stream carries between steps.")
      .def("save",
           [](const Deep::graph::GraphModel& g, const std::string& path, bool trainable)
           { Deep::graph::SaveModel(g, path, trainable); },
           nb::arg("path"), nb::arg("trainable") = true,
           "Writes the model to a safetensors file. trainable=True keeps the optimizer state so training can resume; False writes a run-only file.")
      .def_static("load",
                  [](const std::string& path, size_t batchSize, const std::string& device)
                  { return Deep::graph::LoadModel(path, batchSize, ParseDevice(device)); },
                  nb::arg("path"), nb::arg("batch_size"), nb::arg("device") = "cpu", "Loads a model file written by save().")
      .def("predict",
           [](Deep::graph::GraphModel& g, FloatArray x, size_t outWidth, bool advance)
           {
             CheckArray(x, "x", g.BatchSize(), g.InputWidth());
             if (outWidth != g.OutputWidth())
               throw std::invalid_argument("GraphModel: out_width is " + std::to_string(outWidth) + " but the terminal state is " + std::to_string(g.OutputWidth()) + " wide");
             std::vector<float> out(g.BatchSize() * outWidth);
             g.Predict(x.data(), out.data(), advance);
             return CopyToNewArray<float>(out.data(), {g.BatchSize(), outWidth});
           },
           nb::arg("x"), nb::arg("out_width"), nb::arg("advance") = false,
           "Runs the forward pass on x ([batch, input width]) and returns the terminal prediction [batch, out_width].");
}
