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

template <typename T> T Get(const nb::handle& d, const char* key)
{
  return nb::cast<T>(d[key]);
}

bool Has(const nb::handle& d, const char* key)
{
  return nb::cast<nb::dict>(d).contains(key);
}

OptSpec ParseOpt(const nb::handle& o)
{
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
  if (d.contains("settle"))
  {
    nb::handle s = d["settle"];
    const bool ipc = Has(s, "ipc") && nb::cast<bool>(s["ipc"]);
    const bool epc = Has(s, "epc") && nb::cast<bool>(s["epc"]);
    if (ipc && epc)
      throw std::invalid_argument("GraphModel: ipc and epc cannot both be on");
    spec.settle = ipc ? "ipc" : epc ? "epc" : "plain";
  }
  if (d.contains("compat"))
  {
    nb::handle c = d["compat"];
    spec.compat.feedbackBeforeSettle = Has(c, "feedback_before_settle") && nb::cast<bool>(c["feedback_before_settle"]);
    spec.compat.staleUpdate = Has(c, "stale_update") && nb::cast<bool>(c["stale_update"]);
    spec.compat.zeroStart = Has(c, "zero_start") && nb::cast<bool>(c["zero_start"]);
  }
  if (d.contains("periodic"))
    for (nb::handle j : nb::cast<nb::list>(d["periodic"]))
    {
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
    StateSpec st;
    st.name = Get<std::string>(s, "name");
    st.width = Get<size_t>(s, "width");
    std::string role = Get<std::string>(s, "role");
    st.role = role == "input" ? Role::Input : role == "terminal" ? Role::Terminal : Role::Hidden;
    st.act = resolveActEnum(Get<std::string>(s, "act"));
    st.crossEntropy = Has(s, "loss") && Get<std::string>(s, "loss") == "ce";
    if (Has(s, "precision"))
    {
      nb::handle pr = s["precision"];
      st.precision.kind = Get<std::string>(pr, "kind");
      st.precision.rate = Get<std::string>(pr, "rate");
      if (Has(pr, "order"))
        st.precision.order = Get<std::string>(pr, "order");
    }
    if (Has(s, "pool"))
    {
      nb::handle p = s["pool"];
      st.pool = {nb::cast<int>(p["k_h"]), nb::cast<int>(p["k_w"]), Has(p, "stride_h") ? nb::cast<int>(p["stride_h"]) : nb::cast<int>(p["k_h"]),
                 Has(p, "stride_w") ? nb::cast<int>(p["stride_w"]) : nb::cast<int>(p["k_w"])};
    }
    index[st.name] = (int)spec.states.size();
    spec.states.push_back(st);
  }
  for (nb::handle e : nb::cast<nb::list>(d["edges"]))
  {
    EdgeSpec ed;
    ed.src = index.at(Get<std::string>(e, "src"));
    ed.dst = index.at(Get<std::string>(e, "dst"));
    ed.W = Get<std::string>(e, "W");
    ed.residual = Has(e, "residual") && nb::cast<bool>(e["residual"]);
    ed.temporal = Has(e, "kind") && Get<std::string>(e, "kind") == "temporal";
    if (Has(e, "conv"))
    {
      nb::handle c = e["conv"];
      auto at = [&](const char* key, int fallback) { return Has(c, key) ? nb::cast<int>(c[key]) : fallback; };
      ed.conv = {at("in_c", 0), at("in_h", 0), at("in_w", 0), at("out_c", 0), at("k_h", 0),
                 at("k_w", 0), at("stride_h", 1), at("stride_w", 1), at("pad_h", 0), at("pad_w", 0)};
    }
    if (!e["b"].is_none())
      ed.b = Get<std::string>(e, "b");
    spec.edges.push_back(ed);
  }
  for (auto [k, v] : nb::cast<nb::dict>(d["params"]))
    spec.params[nb::cast<std::string>(k)] = nb::cast<std::vector<size_t>>(v);
  for (nb::handle r : nb::cast<nb::list>(d["rules"]))
  {
    if (Get<std::string>(r, "kind") == "weights")
    {
      WeightRule rule;
      rule.edge = Get<int>(r, "edge");
      rule.opt = ParseOpt(r["opt"]);
      for (nb::handle t : nb::cast<nb::list>(r["error"]))
      {
        ErrorTerm term;
        term.kind = Get<std::string>(t, "kind");
        if (term.kind == "feedback")
        {
          term.via = Get<std::string>(t, "via");
          term.source = index.at(Get<std::string>(t, "source"));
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
      PsiRule rule;
      rule.param = Get<std::string>(r, "param");
      rule.state = index.at(Get<std::string>(r, "state"));
      rule.target = Get<std::string>(r["target"], "kind");
      if (Has(r["target"], "source"))
        rule.source = index.at(Get<std::string>(r["target"], "source"));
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
      spec.psiRules.push_back(rule);
    }
  }
  return spec;
}
} // namespace

void bind_graph(nb::module_& m)
{
  nb::class_<Deep::graph::GraphModel>(m, "GraphModel")
      .def("__init__",
           [](Deep::graph::GraphModel* self, const nb::dict& spec, size_t batchSize, const std::string& device)
           { new (self) Deep::graph::GraphModel(ParseSpec(spec), batchSize, ParseDevice(device)); },
           nb::arg("spec"), nb::arg("batch_size"), nb::arg("device") = "cpu")
      .def("set_param",
           [](Deep::graph::GraphModel& g, const std::string& name, FloatArray a)
           { g.SetParam(name, a.data(), a.size()); })
      .def("get_param",
           [](Deep::graph::GraphModel& g, const std::string& name)
           {
             std::vector<float> buf(g.ParamSize(name));
             g.GetParam(name, buf.data(), buf.size());
             return CopyToNewArray<float>(buf.data(), {buf.size()});
           })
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
           })
      .def("param_size", &Deep::graph::GraphModel::ParamSize)
      .def("set_scalar", &Deep::graph::GraphModel::SetScalar)
      .def("get_scalar", &Deep::graph::GraphModel::GetScalar)
      .def("train_step",
           [](Deep::graph::GraphModel& g, FloatArray x, FloatArray y, int steps)
           { g.TrainStep(x.data(), y.data(), steps); },
           nb::arg("x"), nb::arg("y"), nb::arg("inference_steps") = 1)
      .def("seat", &Deep::graph::GraphModel::Seat)
      .def("reset_stream", &Deep::graph::GraphModel::ResetStream)
      .def("save",
           [](const Deep::graph::GraphModel& g, const std::string& path, bool trainable)
           { Deep::graph::SaveModel(g, path, trainable); },
           nb::arg("path"), nb::arg("trainable") = true)
      .def_static("load",
                  [](const std::string& path, size_t batchSize, const std::string& device)
                  { return Deep::graph::LoadModel(path, batchSize, ParseDevice(device)); },
                  nb::arg("path"), nb::arg("batch_size"), nb::arg("device") = "cpu")
      .def("predict",
           [](Deep::graph::GraphModel& g, FloatArray x, size_t outWidth, bool advance)
           {
             std::vector<float> out(g.BatchSize() * outWidth);
             g.Predict(x.data(), out.data(), advance);
             return CopyToNewArray<float>(out.data(), {g.BatchSize(), outWidth});
           },
           nb::arg("x"), nb::arg("out_width"), nb::arg("advance") = false);
}
