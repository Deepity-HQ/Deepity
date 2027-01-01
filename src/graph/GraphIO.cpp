#include <deepity/graph/GraphIO.h>
#include <deepity/io/Blake3.h>
#include <deepity/io/SafeTensors.h>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace Deep::graph
{
namespace
{
using nlohmann::json;
constexpr const char* kFormatKey = "deepity.graph_format";
constexpr const char* kGraphKey = "deepity.graph";
constexpr const char* kRuntimeKey = "deepity.runtime";
constexpr const char* kHashKey = "deepity.graph_hash";
constexpr int kGraphFormat = 1;

const char* RoleName(Role r)
{
  return r == Role::Input ? "input" : r == Role::Terminal ? "terminal" : "hidden";
}

Role RoleFrom(const std::string& s)
{
  if (s == "input")
    return Role::Input;
  if (s == "terminal")
    return Role::Terminal;
  if (s == "hidden")
    return Role::Hidden;
  throw std::invalid_argument("GraphModel file: unknown state role '" + s + "'");
}

json OptJson(const OptSpec& o)
{
  return {{"kind", o.kind}, {"lr", o.lr}, {"decay", o.decay}, {"args", o.args}};
}

OptSpec OptFrom(const json& j)
{
  OptSpec o{j.at("kind"), j.at("lr"), j.at("decay"), {}};
  if (j.contains("args"))
    o.args = j.at("args").get<std::map<std::string, std::string>>();
  return o;
}

json GraphJson(const GraphSpec& s)
{
  json states = json::array(), edges = json::array();
  for (const StateSpec& st : s.states)
  {
    json state = {{"name", st.name}, {"width", st.width}, {"role", RoleName(st.role)},
                  {"act", (int)st.act}, {"ce", st.crossEntropy}};
    if (!st.precision.kind.empty())
      state["precision"] = {{"kind", st.precision.kind}, {"rate", st.precision.rate}, {"order", st.precision.order}};
    if (st.beliefAct)
      state["belief_act"] = true;
    if (st.pool.kH > 0)
      state["pool"] = {{"k_h", st.pool.kH}, {"k_w", st.pool.kW}, {"stride_h", st.pool.strideH}, {"stride_w", st.pool.strideW}};
    states.push_back(state);
  }
  for (const EdgeSpec& e : s.edges)
    edges.push_back({{"src", e.src}, {"dst", e.dst}, {"W", e.W}, {"b", e.b}, {"residual", e.residual}, {"temporal", e.temporal}, {"scale", e.scale}, {"back", e.back},
                     {"conv", {{"in_c", e.conv.inC}, {"in_h", e.conv.inH}, {"in_w", e.conv.inW}, {"out_c", e.conv.outC},
                               {"k_h", e.conv.kH}, {"k_w", e.conv.kW}, {"stride_h", e.conv.strideH},
                               {"stride_w", e.conv.strideW}, {"pad_h", e.conv.padH}, {"pad_w", e.conv.padW}}}});
  return {{"states", states}, {"edges", edges}, {"settle", s.settle}, {"momentum", s.momentum}, {"energy", s.energy},
          {"compat", {{"feedback_before_settle", s.compat.feedbackBeforeSettle}, {"stale_update", s.compat.staleUpdate}, {"zero_start", s.compat.zeroStart}, {"fresh_errors", s.compat.freshErrors}}}, {"scalars", s.scalars}};
}

json RulesJson(const GraphSpec& s)
{
  json weights = json::array(), psi = json::array(), periodic = json::array();
  for (const WeightRule& r : s.weightRules)
  {
    json terms = json::array();
    for (const ErrorTerm& t : r.error)
      terms.push_back({{"kind", t.kind}, {"via", t.via}, {"source", t.source}, {"apply", t.apply},
                       {"lr", t.lr}, {"decay", t.decay}});
    weights.push_back({{"edge", r.edge}, {"error", terms}, {"opt", OptJson(r.opt)}});
  }
  for (const PsiRule& r : s.psiRules)
    psi.push_back({{"param", r.param}, {"state", r.state}, {"source", r.source}, {"target", r.target},
                   {"opt", OptJson(r.opt)}, {"of", r.of}, {"above", r.above}, {"rate", r.rate}, {"scale", r.scale}});
  for (const PeriodicSpec& p : s.periodic)
    periodic.push_back({{"every", p.every}, {"kind", p.kind}, {"rate", p.rate}, {"params", p.params}});
  return {{"weights", weights}, {"psi", psi}, {"periodic", periodic}};
}

std::set<std::string> EdgeParams(const GraphSpec& s)
{
  std::set<std::string> used;
  for (const EdgeSpec& e : s.edges)
    used.insert({e.W, e.b});
  return used;
}

json ParamsJson(const GraphSpec& s, bool training)
{
  const std::set<std::string> used = EdgeParams(s);
  json out = json::object();
  for (const auto& [name, shape] : s.params)
    if (training || used.count(name))
      out[name] = shape;
  return out;
}

std::string Hash(const std::string& text)
{
  io::Blake3 h;
  h.Update(text.data(), text.size());
  return h.Hex();
}
} // namespace

std::string SpecToJson(const GraphSpec& spec, bool training)
{
  json j = GraphJson(spec);
  j["params"] = ParamsJson(spec, training);
  if (training)
    j["rules"] = RulesJson(spec);
  return j.dump();
}

GraphSpec SpecFromJson(const std::string& text)
{
  GraphSpec s;
  try
  {
    const json j = json::parse(text);
    for (const json& st : j.at("states"))
    {
      s.states.push_back({st.at("name"), st.at("width"), RoleFrom(st.at("role")),
                          (ActivationType)st.at("act").get<int>(), st.at("ce")});
      s.states.back().beliefAct = st.value("belief_act", false);
      if (st.contains("precision"))
        s.states.back().precision = {st["precision"].at("kind"), st["precision"].at("rate"),
                                     st["precision"].at("order")};
      if (st.contains("pool"))
        s.states.back().pool = {st["pool"].at("k_h"), st["pool"].at("k_w"), st["pool"].at("stride_h"), st["pool"].at("stride_w")};
    }
    for (const json& e : j.at("edges"))
    {
      s.edges.push_back({e.at("src"), e.at("dst"), e.at("W"), e.at("b"), e.at("residual"), e.at("temporal")});
      s.edges.back().scale = e.value("scale", 1.0f);
      s.edges.back().back = e.value("back", std::string());
      if (!e.contains("conv"))
        continue;
      const json& c = e["conv"];
      s.edges.back().conv = {c.at("in_c"), c.at("in_h"), c.at("in_w"), c.at("out_c"), c.at("k_h"),
                             c.at("k_w"), c.at("stride_h"), c.at("stride_w"), c.at("pad_h"), c.at("pad_w")};
    }
    s.settle = j.at("settle");
    s.energy = j.value("energy", false);
    s.momentum = j.value("momentum", std::string());
    s.compat.feedbackBeforeSettle = j.at("compat").at("feedback_before_settle");
    s.compat.staleUpdate = j.at("compat").value("stale_update", false);
    s.compat.zeroStart = j.at("compat").value("zero_start", false);
    s.compat.freshErrors = j.at("compat").value("fresh_errors", false);
    s.scalars = j.at("scalars").get<std::map<std::string, float>>();
    s.params = j.at("params").get<std::map<std::string, std::vector<size_t>>>();
    if (!j.contains("rules"))
      return s;
    const json& r = j.at("rules");
    for (const json& w : r.at("weights"))
    {
      WeightRule rule;
      rule.edge = w.at("edge");
      for (const json& t : w.at("error"))
        rule.error.push_back({t.at("kind"), t.at("via"), t.at("source"), t.at("apply"), t.at("lr"), t.at("decay")});
      rule.opt = OptFrom(w.at("opt"));
      s.weightRules.push_back(rule);
    }
    for (const json& p : r.at("psi"))
      s.psiRules.push_back({p.at("param"), p.at("state"), p.at("source"), p.at("target"),
                            OptFrom(p.at("opt")), p.at("of"), p.at("above"), p.at("rate"), p.value("scale", 1.0f)});
    for (const json& p : r.at("periodic"))
      s.periodic.push_back({p.at("every"), p.at("kind"), p.at("rate"), p.at("params")});
  }
  catch (const json::exception& e)
  {
    throw std::invalid_argument(std::string("GraphModel file: the graph is not readable: ") + e.what());
  }
  return s;
}

void SaveModel(const GraphModel& model, const std::string& path, bool trainable)
{
  GraphSpec spec = model.Spec();
  spec.scalars = model.Scalars();
  const std::string full = SpecToJson(spec, trainable);

  io::SafeTensorsWriter writer;
  writer.SetMetadata(kFormatKey, std::to_string(kGraphFormat));
  writer.SetMetadata(kGraphKey, full);
  writer.SetMetadata(kHashKey, Hash(full));
  if (trainable)
  {
    json counters = model.Counters();
    writer.SetMetadata(kRuntimeKey, json{{"counters", counters}, {"steps", model.Steps()}}.dump());
  }

  std::map<std::string, std::vector<float>> data;
  const std::set<std::string> used = EdgeParams(spec);
  for (const auto& [name, shape] : spec.params)
    if (trainable || used.count(name))
    {
      std::vector<float>& v = data["param/" + name];
      v.resize(model.ParamSize(name));
      model.GetParam(name, v.data(), v.size());
      writer.AddTensor("param/" + name, "F32", shape, v.data(), v.size() * sizeof(float));
    }
  for (const std::string& name : model.SlotNames())
    if (trainable || name.rfind("state/", 0) == 0)
    {
      std::vector<float>& v = data[name];
      v.resize(model.SlotSize(name));
      model.GetSlot(name, v.data(), v.size());
      writer.AddTensor(name, "F32", {v.size()}, v.data(), v.size() * sizeof(float));
    }
  writer.Write(path);
}

std::unique_ptr<GraphModel> LoadModel(const std::string& path, size_t batchSize, DeviceType device)
{
  const io::SafeTensorsReader reader(path);
  const auto& meta = reader.Metadata();
  auto need = [&](const char* key) -> const std::string&
  {
    auto it = meta.find(key);
    if (it == meta.end())
      throw std::runtime_error(path + ": not a GraphModel file (no " + key + ")");
    return it->second;
  };
  if (std::stoi(need(kFormatKey)) > kGraphFormat)
    throw std::runtime_error(path + ": written by a newer version of this format");
  const std::string& graph = need(kGraphKey);
  if (need(kHashKey) != Hash(graph))
    throw std::runtime_error(path + ": the graph does not match its hash, the file was edited");

  auto model = std::make_unique<GraphModel>(SpecFromJson(graph), batchSize, device);
  for (const auto& [name, shape] : model->Spec().params)
  {
    const io::TensorEntry* t = reader.Find("param/" + name);
    if (!t)
      continue;
    if (t->dtype != "F32" || t->shape != shape)
      throw std::runtime_error(path + ": param " + name + " does not match the graph");
    std::vector<float> v(model->ParamSize(name));
    reader.Read(*t, v.data(), v.size() * sizeof(float));
    model->SetParam(name, v.data(), v.size());
  }
  const bool trainable = meta.count(kRuntimeKey) > 0;
  for (const std::string& name : model->SlotNames())
  {
    const io::TensorEntry* t = reader.Find(name);
    if (!t && !trainable && name.rfind("state/", 0) != 0)
      continue;
    if (!t || t->ByteSize() != model->SlotSize(name) * sizeof(float))
      throw std::runtime_error(path + ": optimizer buffer " + name + " is missing or the wrong size");
    std::vector<float> v(model->SlotSize(name));
    reader.Read(*t, v.data(), v.size() * sizeof(float));
    model->SetSlot(name, v.data(), v.size());
  }
  if (!trainable)
    return model;
  const json rt = json::parse(meta.at(kRuntimeKey));
  for (const auto& [name, value] : rt.at("counters").items())
    model->SetCounter(name, value);
  model->SetSteps(rt.at("steps"));
  return model;
}
} // namespace Deep::graph
