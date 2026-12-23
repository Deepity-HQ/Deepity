#include "GraphBindings.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <deepity/graph/GraphModel.h>

#include "BindingHelpers.h"

namespace
{
using namespace Deep::graph;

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
  std::string kind = Get<std::string>(o, "kind");
  opt.kind = kind == "adamw" ? OptKind::ADAMW : kind == "adam" ? OptKind::ADAM : OptKind::SGD;
  opt.lr = Get<std::string>(o, "lr");
  if (Has(o, "decay"))
    opt.decay = Get<std::string>(o, "decay");
  return opt;
}

GraphSpec ParseSpec(const nb::dict& d)
{
  GraphSpec spec;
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
    index[st.name] = (int)spec.states.size();
    spec.states.push_back(st);
  }
  for (nb::handle e : nb::cast<nb::list>(d["edges"]))
  {
    EdgeSpec ed;
    ed.src = index.at(Get<std::string>(e, "src"));
    ed.dst = index.at(Get<std::string>(e, "dst"));
    ed.W = Get<std::string>(e, "W");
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
        term.feedback = Get<std::string>(t, "kind") == "feedback";
        if (term.feedback)
        {
          term.via = Get<std::string>(t, "via");
          term.source = index.at(Get<std::string>(t, "source"));
          term.sum = Get<std::string>(t, "apply") == "sum";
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
      rule.source = index.at(Get<std::string>(r["target"], "source"));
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
           [](Deep::graph::GraphModel* self, const nb::dict& spec, size_t batchSize)
           { new (self) Deep::graph::GraphModel(ParseSpec(spec), batchSize); },
           nb::arg("spec"), nb::arg("batch_size"))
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
      .def("train_step",
           [](Deep::graph::GraphModel& g, FloatArray x, FloatArray y, int steps)
           { g.TrainStep(x.data(), y.data(), steps); },
           nb::arg("x"), nb::arg("y"), nb::arg("inference_steps") = 1)
      .def("predict",
           [](Deep::graph::GraphModel& g, FloatArray x, size_t outWidth)
           {
             std::vector<float> out(g.BatchSize() * outWidth);
             g.Predict(x.data(), out.data());
             return CopyToNewArray<float>(out.data(), {g.BatchSize(), outWidth});
           },
           nb::arg("x"), nb::arg("out_width"));
}
