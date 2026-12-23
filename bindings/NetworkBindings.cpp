/**
 * @file NetworkBindings.cpp
 * @brief nanobind bindings for every concrete PC network type. Split out of
 * the former monolithic pybinding.cpp, see LayerBindings.cpp /
 * UtilityBindings.cpp for the rest.
 */
#include "NetworkBindings.h"
#include "BindingHelpers.h"

#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <deepity/utils/ModelIO.h>
#include <deepity/utils/QuantFormat.h>

#include <deepity/networks/ConvPCNetwork.h>
#include <deepity/networks/DirectKPPCNetwork.h>
#include <deepity/networks/DiscriminativePCNetwork.h>
#include <deepity/networks/FullConvPCNetwork.h>
#include <deepity/networks/FullPCNetwork.h>
#include <deepity/networks/FullPCNetworkT.h>
#include <deepity/networks/GaussSeidelPCNetwork.h>
#include <deepity/networks/SimpleConvPCNetwork.h>
#include <deepity/networks/SimplePCNetwork.h>

// ============================================================================
// Internal Helpers
// ============================================================================
namespace
{

/// @brief Adds the file-IO methods the self-describing Python classes build on (`_save`,
/// `_save_checkpoint`, `_load_checkpoint`, `_load_weights`) to an already registered network class.
/// Underscore names keep them apart from each class's own `save`/`load`.
template <typename NetT> void BindModelFiles(nb::module_& m, const char* className)
{
  auto cls = nb::borrow<nb::class_<NetT>>(m.attr(className));
  cls.def(
         "_save",
         [](const NetT& self, const std::string& filepath, const std::map<std::string, std::string>& metadata,
            uint64_t maxShardBytes)
         {
           return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                    : Deep::ModelIO::Save(self, filepath, metadata);
         },
         nb::arg("filepath"), nb::arg("metadata"), nb::arg("max_shard_bytes") = 0)
      .def(
          "_save_checkpoint",
          [](const NetT& self, const std::string& filepath, const std::map<std::string, std::string>& metadata,
             uint64_t maxShardBytes)
          {
            return maxShardBytes > 0
                       ? Deep::ModelIO::SaveCheckpointSharded(self, filepath, maxShardBytes, metadata)
                       : Deep::ModelIO::SaveCheckpoint(self, filepath, metadata);
          },
          nb::arg("filepath"), nb::arg("metadata"), nb::arg("max_shard_bytes") = 0)
      .def(
          "_load_checkpoint",
          [](NetT& self, const std::string& filepath) { return Deep::ModelIO::LoadCheckpoint(self, filepath); },
          nb::arg("filepath"))
      .def(
          "_load_weights",
          [](NetT& self, const std::string& filepath, bool strict,
             const std::function<std::string(const std::string&)>& rename)
          {
            const auto r = Deep::ModelIO::LoadWeights(self, filepath, strict, rename);
            return std::make_pair(r.missing, r.unexpected);
          },
          nb::arg("filepath"), nb::arg("strict") = true, nb::arg("rename") = nb::none());
}

template <typename NetT> void BindCommonPCNetwork(nb::class_<NetT>& cls, const char* className)
{
  cls.def(nb::init<int>(), nb::arg("batch_size"), "Construct a network with a fixed batch size.")
      .def("invalidate_captured_graphs", &NetT::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "randomize_weights",
          [](NetT& self, std::optional<uint32_t> seed, const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Initialize every layer's weights randomly. `distribution` e.g. \"normal(0,1)\" or "
          "\"uniform(-0.3,0.3)\"; the default lets each layer fall back to its own existing init.")
      .def(
          "clamp_input",
          [](NetT& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("compile", &NetT::Compile, "Compiles all layers into a contiguous block.")
      .def("calculate_state", &NetT::CalculateState, "Compute the total network energy.")
      .def("update_state", &NetT::UpdateState, "Run one inference step.")
      .def("set_use_cross_entropy", &NetT::SetUseCrossEntropy, nb::arg("enabled"),
           "Uses softmax cross-entropy error on the terminal layer only. OFF by default.")
      .def("set_center_weights", &NetT::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &NetT::UpdateWeights, "Apply weight updates to every layer.")
      .def("reset_state", &NetT::ResetState, "Resets the beliefs 'z' on every layer.")
      .def("get_terminal_layer",
           &NetT::GetTerminalLayer,
           nb::rv_policy::reference,
           "Return the last layer.")
      .def_prop_ro("batch_size", &NetT::GetBatchSize, "Number of samples processed per call.")
      .def_prop_ro(
          "layers",
          [](NetT& self)
          {
            nb::list result;
            for (const auto& layer : self.GetLayers())
              result.append(nb::cast(layer.get(), nb::rv_policy::reference));
            return result;
          },
          "List of layer objects owned by the network.")
      .def(
          "save",
          [](const NetT& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save this network's weights to filepath, with optional string metadata entries "
          "(e.g. 'deepity.model'). Raises on any failure.")
      .def(
          "load",
          [](NetT& self, const std::string& filepath) { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def(
          "load_weights",
          [](NetT& self, const std::string& filepath, bool strict,
             const std::function<std::string(const std::string&)>& rename)
          {
            const auto r = Deep::ModelIO::LoadWeights(self, filepath, strict, rename);
            return std::make_pair(r.missing, r.unexpected);
          },
          nb::arg("filepath"), nb::arg("strict") = true, nb::arg("rename") = nb::none(),
          "Load weights from any safetensors file. rename(file_name) -> deepity name. Returns "
          "(missing, unexpected) names; with strict=True any mismatch raises.")
      .def("__len__", [](const NetT& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](NetT& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [className](const NetT& self)
           {
             return "<" + std::string(className) +
                    " layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           });
}

/// @brief Templated counterpart to FullPCNetwork's own manual (not
/// BindCommonPCNetwork-based) binding block below, for
/// FullPCNetworkT<T, AccumT>. Not built on BindCommonPCNetwork() --
/// like FullPCNetwork itself, FullPCNetworkT's API shape (Step()/
/// EPCStep() settling, not CalculateState()/UpdateState()) differs from
/// the networks that helper actually fits. Bound once per supported
/// (T, AccumT) pair from bind_networks() below, each producing its own
/// distinct Python class ("FullPCNetwork_f32", "FullPCNetwork_f64", ...).
/// Requires BindFullPCLayerT<T, AccumT>() to have already registered
/// FullPCLayerT<T, AccumT>'s Python type (bind_layers() runs before
/// bind_networks(), see pybinding.cpp) -- get_terminal_layer()/layers
/// below return that type.
template <typename T, typename AccumT>
void BindFullPCNetworkT(nb::module_& m, const char* className)
{
  using NetT = Deep::FullPCNetworkT<T, AccumT>;
  using LayerT = Deep::FullPCLayerT<T, AccumT>;

  nb::class_<NetT>(m,
                   className,
                   "Predictive Coding Network combining muPC scaling, optional residual "
                   "connections, and DKP direct feedback, templated over its storage type -- "
                   "see FullPCNetwork for the float32 default.")
      .def("invalidate_captured_graphs", &NetT::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. No-op on CPU.")
      .def(
          "__init__",
          [](NetT* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) NetT(batch_size, dt);
          },
          nb::arg("batch_size"), nb::arg("device") = "cpu",
          "Constructs an empty network; call add_layer() for each layer, "
          "then compile().")
      .def(
          "add_layer",
          [](NetT& self, size_t size, size_t next_size, size_t terminal_size, AccumT lr,
             AccumT ir, AccumT fl, AccumT lmbda, const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size, next_size, terminal_size, lr, ir, fl, lmbda,
                         resolveActEnum(activation), resolveActEnum(activation_deriv));
          },
          nb::arg("size"), nb::arg("next_size"), nb::arg("terminal_size"),
          nb::arg("lr") = AccumT(1e-6), nb::arg("ir") = AccumT(0.1), nb::arg("fl") = AccumT(1e-4),
          nb::arg("lmbda") = AccumT(1e-2), nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu")
      .def("set_use_mu_pc_scaling", &NetT::SetUseMuPCScaling, nb::arg("enabled"),
           "Enables muPC's full Table 1 parameterization (per-layer forward "
           "scale `a` plus unit-variance weight init). Only takes effect if "
           "set before compile(). OFF by default.")
      .def("set_use_residual_connections", &NetT::SetUseResidualConnections, nb::arg("enabled"),
           "Enables a skip connection (mu += z, after activation) on every "
           "middle hidden layer. Requires matching width between a layer's "
           "input and output; compile() raises otherwise. Only takes effect "
           "if set before compile(). OFF by default.")
      .def("set_use_ipc", &NetT::SetUseIPC, nb::arg("enabled"),
           "Enables incremental PC: update_weights() runs every settling "
           "step instead of once after settling completes. OFF by default.")
      .def("set_use_epc", &NetT::SetUseEPC, nb::arg("enabled"),
           "Enables error-based PC: each settling step becomes one full "
           "forward+backward sweep through every hidden layer, instead of "
           "the usual one-hop local message. OFF by default.")
      .def("set_use_momentum", &NetT::SetUseMomentum, nb::arg("enabled"),
           nb::arg("beta") = AccumT(0.9),
           "Enables momentum (inertial) settling on every layer. OFF by default.")
      .def("set_use_cross_entropy", &NetT::SetUseCrossEntropy, nb::arg("enabled"),
           "Enables softmax cross-entropy energy on the terminal layer only "
           "(plain Gaussian energy everywhere else). OFF by default.")
      .def(
          "set_use_bidirectional",
          [](NetT& self, bool enabled, AccumT alpha_gen, AccumT alpha_disc,
             const std::string& input_activation)
          { self.SetUseBidirectional(enabled, alpha_gen, alpha_disc, resolveActEnum(input_activation)); },
          nb::arg("enabled"), nb::arg("alpha_gen") = AccumT(0.01), nb::arg("alpha_disc") = AccumT(1),
          nb::arg("input_activation") = "tanh",
          "Enables bidirectional PC: every layer also learns top-down weights, and the "
          "bottom-up and top-down errors are weighted by alpha_disc and alpha_gen. Replaces "
          "DKP direct feedback. CPU only. Only takes effect if set before compile(). OFF by default.")
      .def("compile", &NetT::Compile,
           "Loads all layers into one contiguous block of memory. Also "
           "applies set_use_mu_pc_scaling()/set_use_residual_connections()'s "
           "effects, if either was enabled beforehand.")
      .def(
          "randomize_weights",
          [](NetT& self, std::optional<uint32_t> seed, const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(), nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def("reset_state", &NetT::ResetState, "Resets the beliefs z on every layer.")
      .def(
          "clamp_input",
          [](NetT& self, TArray<AccumT> input)
          {
            std::vector<T> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("project_forward", &NetT::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def("calculate_terminal_error", &NetT::CalculateTerminalError,
           "Computes the terminal layer's error/energy against its clamped target.")
      .def("direct_feedback_update", &NetT::DirectFeedbackUpdate,
           "Perturbs every layer's W using the layer above's Psi and the "
           "terminal layer's error, the DFA phase, run once per batch "
           "before settling begins.")
      .def("step", &NetT::Step, "Runs one settling step (calculate_state + update_state) on every layer.")
      .def("set_center_weights", &NetT::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("set_feedback_through_optimizer", &NetT::SetFeedbackThroughOptimizer, nb::arg("enabled"),
           "Trains the hidden layers' W and b from the direct-feedback error through the configured optimizer "
           "at the learning rate; the feedback rate then drives Psi only. CPU only, not combinable with iPC. "
           "Experimental.")
      .def("get_feedback_through_optimizer", &NetT::GetFeedbackThroughOptimizer,
           "Whether the direct-feedback error trains W and b through the optimizer.")
      .def("update_weights", &NetT::UpdateWeights, "Applies weight updates to every layer.")
      .def(
          "set_optimizer",
          [](NetT& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the forward weights W: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def(
          "set_psi_optimizer",
          [](NetT& self, const std::string& opt)
          {
            self.SetPsiOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the feedback weights Psi: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("set_learning_rate", &NetT::SetLearningRate, nb::arg("lr"),
           "Sets the learning rate for the forward weights W, on every layer.")
      .def("set_feedback_rate", &NetT::SetFeedbackRate, nb::arg("fl"),
           "Sets the learning rate for the feedback weights Psi, on every layer.")
      .def(
          "train_step",
          [](NetT& self, TArray<AccumT> x, TArray<AccumT> y, int inference_steps)
          {
            std::vector<T> xvec(x.data(), x.data() + x.size());
            std::vector<T> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, inference_steps);
          },
          nb::arg("x"), nb::arg("y"), nb::arg("inference_steps") = 1,
          "Runs one training step on a single batch: a direct feedback "
          "alignment update, then settling for `inference_steps` "
          "iterations before updating weights.\n"
          "@return The final settling step's total energy, before weight updates.")
      .def(
          "predict",
          [](NetT& self, TArray<AccumT> x, int inference_steps) -> nb::object
          {
            std::vector<T> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<T> result = self.Predict(xvec, inference_steps);
            LayerT* terminal = self.GetTerminalLayer();
            auto shape = {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()};
            if constexpr (!std::is_same_v<T, AccumT>)
              return nb::cast(DecodeCopyToNewArray<T, AccumT>(result.data(), shape));
            else
              return nb::cast(CopyToNewArray(result.data(), shape));
          },
          nb::arg("x"), nb::arg("inference_steps"),
          "Forward prediction: clamp input, settle for `inference_steps` "
          "iterations with no DFA perturbation and no target clamped.\n"
          "@return The terminal layer's beliefs.")
      .def(
          "generate",
          [](NetT& self, TArray<AccumT> y, int inference_steps) -> nb::object
          {
            std::vector<T> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            std::vector<T> result = self.Generate(yvec, inference_steps);
            LayerT* input = self.GetLayers().front().get();
            auto shape = {(size_t)input->GetBatchSize(), (size_t)input->GetInputSize()};
            if constexpr (!std::is_same_v<T, AccumT>)
              return nb::cast(DecodeCopyToNewArray<T, AccumT>(result.data(), shape));
            else
              return nb::cast(CopyToNewArray(result.data(), shape));
          },
          nb::arg("y"), nb::arg("inference_steps"),
          "bPC generation: clamp the terminal layer to `y`, leave the input layer free and "
          "settle for `inference_steps` iterations.\n"
          "@return The input layer's beliefs.")
      .def_prop_ro("batch_size", &NetT::GetBatchSize, "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](NetT& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def("get_terminal_layer", &NetT::GetTerminalLayer, nb::rv_policy::reference,
           "Returns the last layer.")
      .def(
          "save_checkpoint",
          [](const NetT& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveCheckpointSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::SaveCheckpoint(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save weights plus optimizer state (Adam/AdamW moments and step counters) so training "
          "can resume exactly. CPU networks only. Raises on any failure.")
      .def(
          "load_checkpoint",
          [](NetT& self, const std::string& filepath)
          { return Deep::ModelIO::LoadCheckpoint(self, filepath); },
          nb::arg("filepath"),
          "Restore weights and optimizer state from a file written by save_checkpoint(). Raises if "
          "the file is not a checkpoint or does not match this network.")
      .def(
          "save",
          [](const NetT& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save this network's weights to filepath, with optional string metadata entries "
          "(e.g. 'deepity.model'). Raises on any failure.")
      .def(
          "load",
          [](NetT& self, const std::string& filepath) { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def(
          "load_weights",
          [](NetT& self, const std::string& filepath, bool strict,
             const std::function<std::string(const std::string&)>& rename)
          {
            const auto r = Deep::ModelIO::LoadWeights(self, filepath, strict, rename);
            return std::make_pair(r.missing, r.unexpected);
          },
          nb::arg("filepath"), nb::arg("strict") = true, nb::arg("rename") = nb::none(),
          "Load weights from any safetensors file. rename(file_name) -> deepity name. Returns "
          "(missing, unexpected) names; with strict=True any mismatch raises.")
      .def("__len__", [](const NetT& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](NetT& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [className](const NetT& self)
           {
             return "<" + std::string(className) +
                    " layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           });
}

} // namespace

// ============================================================================
// Network Bindings
// ============================================================================
void bind_networks(nb::module_& m)
{
  auto discNetCls = nb::class_<Deep::DiscriminativePCNetwork>(
      m, "DiscriminativePCNetwork", "Predictive Coding Network.");
  BindCommonPCNetwork<Deep::DiscriminativePCNetwork>(discNetCls, "DiscriminativePCNetwork");
  discNetCls
      .def(
          "__init__",
          [](Deep::DiscriminativePCNetwork* self, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::DiscriminativePCNetwork(dt);
          },
          nb::arg("device") = "cpu",
          "Construct a network with automatic batch-size detection, on the given device.")
      .def(
          "__init__",
          [](Deep::DiscriminativePCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::DiscriminativePCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").")
      .def(
          "add_layer",
          [](Deep::DiscriminativePCNetwork& self,
             int size,
             int next_size,
             float lr,
             float ir,
             float pr,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size,
                          next_size,
                          lr,
                          ir,
                          pr,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("size"),
          nb::arg("next_size"),
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("pr") = 0.01f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a layer to the network.")
      .def("set_inference_rate",
           &Deep::DiscriminativePCNetwork::SetInferenceRate,
           "Sets the inference rate of each layer.",
           nb::arg("ir"))
      .def("set_learning_rate",
           &Deep::DiscriminativePCNetwork::SetLearningRate,
           "Sets the learning rate of each layer.",
           nb::arg("lr"))
      .def("set_precision_rate",
           &Deep::DiscriminativePCNetwork::SetPrecisionRate,
           "Sets the precision rate of each layer.",
           nb::arg("pr"))
      .def("set_lambda",
           &Deep::DiscriminativePCNetwork::SetLambda,
           "Sets lambda of each layer.",
           nb::arg("l"))
      .def(
          "set_optimizer",
          [](Deep::DiscriminativePCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for weight updates: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("save",
           &Deep::DiscriminativePCNetwork::Save,
           "Saves the network architecture and weights to a structured directory.",
           nb::arg("dir_path"))
      .def("load",
           &Deep::DiscriminativePCNetwork::Load,
           "Loads network weights from a structured directory into the compiled MemoryArena.",
           nb::arg("dir_path"))
      .def("update_precision",
           &Deep::DiscriminativePCNetwork::UpdatePrecision,
           "Apply precision updates to every layer.")
      .def("project_forward", &Deep::DiscriminativePCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def(
          "train_step",
          [](Deep::DiscriminativePCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Runs one training step on a single batch: clamp, settle for `steps` iterations, update "
          "the weights and precisions, unclamp.\n"
          "@return The network's energy after the weight update.")
      .def(
          "predict",
          [](Deep::DiscriminativePCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, steps);
            auto* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Runs inference on `x`, settling for `steps` iterations.\n"
          "@return The terminal layer's beliefs.")
      .def(
          "train_step_with_projection",
          [](Deep::DiscriminativePCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            return self.TrainStepWithProjection(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Same as train_step(), but initializes every layer's beliefs via "
          "a forward projection pass first.")
      .def(
          "predict_with_projection",
          [](Deep::DiscriminativePCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> result = self.PredictWithProjection(xvec, steps);
            Deep::DiscriminativePCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Same as predict(), but initializes every layer's beliefs via a "
          "forward projection pass first.");

  auto simpleNetCls = nb::class_<Deep::SimplePCNetwork>(
      m, "SimplePCNetwork", "Predictive Coding Network built from SimplePCLayers.");
  BindCommonPCNetwork<Deep::SimplePCNetwork>(simpleNetCls, "SimplePCNetwork");
  simpleNetCls.def(
      "__init__",
      [](Deep::SimplePCNetwork* self, int batch_size, const std::string& device)
      {
        Deep::DeviceType dt = (device == "cuda" || device == "gpu") ? Deep::DeviceType::DEVICE_GPU
                                                                    : Deep::DeviceType::DEVICE_CPU;
        new (self) Deep::SimplePCNetwork(batch_size, dt);
      },
      nb::arg("batch_size"),
      nb::arg("device") = "cpu",
      "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").");
  simpleNetCls
      .def(
          "add_layer",
          [](Deep::SimplePCNetwork& self,
             int size,
             int next_size,
             float lr,
             float ir,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size,
                          next_size,
                          lr,
                          ir,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("size"),
          nb::arg("next_size"),
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a layer to the network.")
      .def(
          "set_optimizer",
          [](Deep::SimplePCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer: ADAM, ADAMW, or SGD.")
      .def("project_forward",
           &Deep::SimplePCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call AFTER clamp_input(), BEFORE "
           "the settling loop.")
      .def(
          "train_step",
          [](Deep::SimplePCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Runs one training step on a single batch: clamp, settle for `steps` iterations, update "
          "the weights, unclamp.\n"
          "@return The energy of the last settling step (0 if `steps` is 0), before the weight update.")
      .def(
          "predict",
          [](Deep::SimplePCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, steps);
            auto* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Runs inference on `x`, settling for `steps` iterations.\n"
          "@return The terminal layer's beliefs.")
      .def(
          "train_step_with_projection",
          [](Deep::SimplePCNetwork& self, FloatArray x, FloatArray y, int steps, bool computeEnergy)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            return self.TrainStepWithProjection(xvec, yvec, steps, computeEnergy);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          nb::arg("computeEnergy") = true,
          "Same as train_step(), but initializes every layer's beliefs via "
          "a forward projection pass first. Skipping energy computation "
          "(computeEnergy=False) saves a little time when the caller "
          "doesn't need the returned value.")
      .def(
          "predict_with_projection",
          [](Deep::SimplePCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> out_beliefs = self.PredictWithProjection(xvec, steps);
            return CopyToNewArray(out_beliefs.data(), {out_beliefs.size()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Runs forward-projection init and settling loop entirely in C++, returning terminal "
          "beliefs.");

  nb::class_<Deep::GaussSeidelPCNetwork>(
      m, "GaussSeidelPCNetwork", "Predictive Coding Network with Gauss-Seidel settling dynamics.")
      .def("invalidate_captured_graphs", &Deep::GaussSeidelPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::GaussSeidelPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::GaussSeidelPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").")
      .def(
          "add_layer",
          [](Deep::GaussSeidelPCNetwork& self,
             int size,
             int next_size,
             float lr,
             float ir,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size,
                          next_size,
                          lr,
                          ir,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("size"),
          nb::arg("next_size"),
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a layer to the network.")
      .def("compile", &Deep::GaussSeidelPCNetwork::Compile,
           "Compiles all layers into a contiguous block.")
      .def(
          "randomize_weights",
          [](Deep::GaussSeidelPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def("reset_state", &Deep::GaussSeidelPCNetwork::ResetState,
           "Resets the beliefs z on every layer.")
      .def(
          "clamp_input",
          [](Deep::GaussSeidelPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("step", &Deep::GaussSeidelPCNetwork::Step,
           "Runs one Gauss-Seidel settling step (calculate_state + update_state) on every layer.")
      .def("set_use_cross_entropy", &Deep::GaussSeidelPCNetwork::SetUseCrossEntropy, nb::arg("enabled"),
           "Uses softmax cross-entropy error on the terminal layer only. OFF by default.")
      .def("set_center_weights", &Deep::GaussSeidelPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &Deep::GaussSeidelPCNetwork::UpdateWeights,
           "Applies weight updates to every layer.")
      .def("project_forward", &Deep::GaussSeidelPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def(
          "set_optimizer",
          [](Deep::GaussSeidelPCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for weight updates: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("set_learning_rate", &Deep::GaussSeidelPCNetwork::SetLearningRate,
           "Sets the learning rate used for weight updates, on every layer.")
      .def(
          "train_step",
          [](Deep::GaussSeidelPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Runs one training step on a single batch, settling for `steps` "
          "Gauss-Seidel iterations before updating weights.\n"
          "@return Total settling energy accumulated over `steps`.")
      .def(
          "train_step_with_projection",
          [](Deep::GaussSeidelPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStepWithProjection(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Same as train_step(), but initializes every layer's beliefs via "
          "a forward projection pass first.")
      .def(
          "predict",
          [](Deep::GaussSeidelPCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, steps);
            Deep::GaussSeidelPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Run inference on `x`, settling for `steps` Gauss-Seidel iterations.\n"
          "@return The terminal layer's beliefs.")
      .def_prop_ro("batch_size", &Deep::GaussSeidelPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::GaussSeidelPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def(
          "save",
          [](const Deep::GaussSeidelPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0, "Save this network's weights to filepath.")
      .def(
          "load",
          [](Deep::GaussSeidelPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def(
          "load_weights",
          [](Deep::GaussSeidelPCNetwork& self, const std::string& filepath, bool strict,
             const std::function<std::string(const std::string&)>& rename)
          {
            const auto r = Deep::ModelIO::LoadWeights(self, filepath, strict, rename);
            return std::make_pair(r.missing, r.unexpected);
          },
          nb::arg("filepath"), nb::arg("strict") = true, nb::arg("rename") = nb::none(),
          "Load weights from any safetensors file. rename(file_name) -> deepity name. Returns "
          "(missing, unexpected) names; with strict=True any mismatch raises.")
      .def("__len__",
           [](const Deep::GaussSeidelPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::GaussSeidelPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal);

  nb::class_<Deep::DirectKPPCNetwork>(
      m,
      "DirectKPPCNetwork",
      "Predictive Coding Network with Direct Kolen-Pollack feedback alignment.")
      .def("invalidate_captured_graphs", &Deep::DirectKPPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::DirectKPPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::DirectKPPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").")
      .def(
          "add_layer",
          [](Deep::DirectKPPCNetwork& self,
             size_t size,
             size_t next_size,
             size_t terminal_size,
             float lr,
             float ir,
             float fl,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size,
                          next_size,
                          terminal_size,
                          lr,
                          ir,
                          fl,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("size"),
          nb::arg("next_size"),
          nb::arg("terminal_size"),
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("fl") = 1e-4f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a layer to the network.")
      .def("compile", &Deep::DirectKPPCNetwork::Compile,
           "Compiles all layers into a contiguous block.")
      .def(
          "randomize_weights",
          [](Deep::DirectKPPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def("reset_state", &Deep::DirectKPPCNetwork::ResetState,
           "Resets the beliefs z on every layer.")
      .def(
          "clamp_input",
          [](Deep::DirectKPPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("project_forward", &Deep::DirectKPPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def("calculate_terminal_error", &Deep::DirectKPPCNetwork::CalculateTerminalError,
           "Computes the terminal layer's error/energy against its clamped target.")
      .def("direct_feedback_update", &Deep::DirectKPPCNetwork::DirectFeedbackUpdate,
           "Perturbs every layer's W using the layer above's Psi and the "
           "terminal layer's error, the DFA phase, run once per batch "
           "before settling begins.")
      .def("step", &Deep::DirectKPPCNetwork::Step,
           "Runs one settling step (calculate_state + update_state) on every layer.")
      .def("update_weights", &Deep::DirectKPPCNetwork::UpdateWeights,
           "Applies weight updates to every layer.")
      .def("set_center_weights", &Deep::DirectKPPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each hidden layer's W rows after every weight update.")
      .def(
          "set_optimizer",
          [](Deep::DirectKPPCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the forward weights W: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def(
          "set_psi_optimizer",
          [](Deep::DirectKPPCNetwork& self, const std::string& opt)
          {
            self.SetPsiOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the feedback weights Psi: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("set_learning_rate", &Deep::DirectKPPCNetwork::SetLearningRate, nb::arg("lr"),
           "Sets the learning rate for the forward weights W, on every layer.")
      .def("set_feedback_rate", &Deep::DirectKPPCNetwork::SetFeedbackRate, nb::arg("fl"),
           "Sets the learning rate for the feedback weights Psi, on every layer.")
      .def("set_inference_rate", &Deep::DirectKPPCNetwork::SetInferenceRate, nb::arg("ir"),
           "Sets the inference (settling) rate on every layer.")
      .def("set_lambda", &Deep::DirectKPPCNetwork::SetLambda, nb::arg("lmbda"),
           "Sets the weight decay coefficient on every layer.")
      .def("set_psi_decay", &Deep::DirectKPPCNetwork::SetPsiDecay, nb::arg("decay"),
           "Sets Psi's own decay on every layer; negative keeps the legacy behavior.")
      .def("set_psi_chain", &Deep::DirectKPPCNetwork::SetPsiChain, nb::arg("enabled"),
           "Psi follows the chain of transposed weights (direct feedback propagation) instead of "
           "Kolen-Pollack. CPU only, Psi must use SGD.")
      .def("get_psi_chain", &Deep::DirectKPPCNetwork::GetPsiChain, "Whether Psi follows the transposed-weight chain.")
      .def("set_use_cross_entropy", &Deep::DirectKPPCNetwork::SetUseCrossEntropy, nb::arg("enabled"),
           "Uses softmax cross-entropy error on the terminal layer only. OFF by default.")
      .def(
          "train_step",
          [](Deep::DirectKPPCNetwork& self, FloatArray x, FloatArray y, int inference_steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, inference_steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("inference_steps") = 1,
          "Runs one training step on a single batch: a direct feedback "
          "alignment update, then settling for `inference_steps` "
          "iterations before updating weights.\n"
          "@return The final settling step's total energy, before weight updates.")
      .def(
          "predict",
          [](Deep::DirectKPPCNetwork& self, FloatArray x, int inference_steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, inference_steps);
            Deep::DirectKPPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("inference_steps"),
          "Forward prediction: clamp input, settle for `inference_steps` "
          "iterations with no DFA perturbation and no target clamped.\n"
          "@return The terminal layer's beliefs.")
      .def_prop_ro("batch_size", &Deep::DirectKPPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::DirectKPPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def("get_terminal_layer",
           &Deep::DirectKPPCNetwork::GetTerminalLayer,
           nb::rv_policy::reference,
           "Returns the last layer.")
      .def(
          "save_checkpoint",
          [](const Deep::DirectKPPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveCheckpointSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::SaveCheckpoint(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save weights plus optimizer state (Adam/AdamW moments and step counters) so training "
          "can resume exactly. CPU networks only. Raises on any failure.")
      .def(
          "load_checkpoint",
          [](Deep::DirectKPPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::LoadCheckpoint(self, filepath); },
          nb::arg("filepath"),
          "Restore weights and optimizer state from a file written by save_checkpoint(). Raises if "
          "the file is not a checkpoint or does not match this network.")
      .def(
          "save",
          [](const Deep::DirectKPPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0, "Save this network's weights to filepath.")
      .def(
          "load",
          [](Deep::DirectKPPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def(
          "load_weights",
          [](Deep::DirectKPPCNetwork& self, const std::string& filepath, bool strict,
             const std::function<std::string(const std::string&)>& rename)
          {
            const auto r = Deep::ModelIO::LoadWeights(self, filepath, strict, rename);
            return std::make_pair(r.missing, r.unexpected);
          },
          nb::arg("filepath"), nb::arg("strict") = true, nb::arg("rename") = nb::none(),
          "Load weights from any safetensors file. rename(file_name) -> deepity name. Returns "
          "(missing, unexpected) names; with strict=True any mismatch raises.")
      .def("__len__", [](const Deep::DirectKPPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::DirectKPPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [](const Deep::DirectKPPCNetwork& self)
           {
             return "<DirectKPPCNetwork layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           });

  nb::class_<Deep::FullPCNetwork>(m,
                                  "FullPCNetwork",
                                  "Predictive Coding Network combining muPC scaling, optional "
                                  "residual connections, and DKP direct feedback, every extra OFF "
                                  "by default, matching FullPCLayer's own defaults.")
      .def("invalidate_captured_graphs", &Deep::FullPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::FullPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::FullPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").")
      .def(
          "add_layer",
          [](Deep::FullPCNetwork& self,
             size_t size,
             size_t next_size,
             size_t terminal_size,
             float lr,
             float ir,
             float fl,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(size,
                          next_size,
                          terminal_size,
                          lr,
                          ir,
                          fl,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("size"),
          nb::arg("next_size"),
          nb::arg("terminal_size"),
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("fl") = 1e-4f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a layer to the network.")
      .def("set_use_mu_pc_scaling",
           &Deep::FullPCNetwork::SetUseMuPCScaling,
           nb::arg("enabled"),
           "Enable/disable muPC's full Table 1 parameterization: per-layer "
           "forward scaling (`a`) AND unit-variance weight init, in place "
           "of plain PC's fan-scaled init. OFF by default. Must be called "
           "before compile() and before randomize_weights().")
      .def("set_use_residual_connections",
           &Deep::FullPCNetwork::SetUseResidualConnections,
           nb::arg("enabled"),
           "Enable/disable residual/skip connections on middle hidden "
           "layers. OFF by default. Must be called before compile(), "
           "compile() raises ValueError if enabled middle layers don't "
           "have matching width.")
      .def("set_use_ipc",
           &Deep::FullPCNetwork::SetUseIPC,
           nb::arg("enabled"),
           "Weights are updated every settling step instead of at the end of all steps when "
           "enabled.")
      .def("set_use_epc",
           &Deep::FullPCNetwork::SetUseEPC,
           nb::arg("enabled"),
           "Enable/disable ePC settling: each settling step becomes a full forward+backward "
           "sweep through every hidden layer (exact PC gradient, no signal decay with depth) "
           "instead of the usual one-hop local update. OFF by default.")
      .def("set_use_momentum",
           &Deep::FullPCNetwork::SetUseMomentum,
           nb::arg("enabled"),
           nb::arg("beta") = 0.9f,
           "Enable/disable momentum (inertial) settling on every layer. "
           "OFF by default. beta is the EMA decay (higher = more smoothing).")
      .def("set_use_cross_entropy",
           &Deep::FullPCNetwork::SetUseCrossEntropy,
           nb::arg("enabled"),
           "Enable/disable softmax cross-entropy energy on the terminal layer "
           "only (not every layer). OFF by default (plain Gaussian energy).")
      .def("compile", &Deep::FullPCNetwork::Compile,
           "Loads all layers into one contiguous block of memory. Also "
           "applies set_use_mu_pc_scaling()/set_use_residual_connections()'s "
           "effects, if either was enabled beforehand.")
      .def(
          "randomize_weights",
          [](Deep::FullPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def("reset_state", &Deep::FullPCNetwork::ResetState,
           "Resets the beliefs z on every layer.")
      .def(
          "clamp_input",
          [](Deep::FullPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("project_forward", &Deep::FullPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def("calculate_terminal_error", &Deep::FullPCNetwork::CalculateTerminalError,
           "Computes the terminal layer's error/energy against its clamped target.")
      .def("direct_feedback_update", &Deep::FullPCNetwork::DirectFeedbackUpdate,
           "Perturbs every layer's W using the layer above's Psi and the "
           "terminal layer's error, the DFA phase, run once per batch "
           "before settling begins.")
      .def("step", &Deep::FullPCNetwork::Step,
           "Runs one settling step (calculate_state + update_state) on every layer.")
      .def("set_center_weights", &Deep::FullPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &Deep::FullPCNetwork::UpdateWeights,
           "Applies weight updates to every layer.")
      .def(
          "set_optimizer",
          [](Deep::FullPCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the forward weights W: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def(
          "set_psi_optimizer",
          [](Deep::FullPCNetwork& self, const std::string& opt)
          {
            self.SetPsiOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the feedback weights Psi: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("set_learning_rate", &Deep::FullPCNetwork::SetLearningRate, nb::arg("lr"),
           "Sets the learning rate for the forward weights W, on every layer.")
      .def("set_feedback_rate", &Deep::FullPCNetwork::SetFeedbackRate, nb::arg("fl"),
           "Sets the learning rate for the feedback weights Psi, on every layer.")
      .def(
          "train_step",
          [](Deep::FullPCNetwork& self, FloatArray x, FloatArray y, int inference_steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, inference_steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("inference_steps") = 1,
          "Runs one training step on a single batch: a direct feedback "
          "alignment update, then settling for `inference_steps` "
          "iterations before updating weights.\n"
          "@return The final settling step's total energy, before weight updates.")
      .def(
          "predict",
          [](Deep::FullPCNetwork& self, FloatArray x, int inference_steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, inference_steps);
            Deep::FullPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("inference_steps"),
          "Forward prediction: clamp input, settle for `inference_steps` "
          "iterations with no DFA perturbation and no target clamped.\n"
          "@return The terminal layer's beliefs.")
      .def_prop_ro("stream_handle", &Deep::FullPCNetwork::GetStreamHandle,
                   "This network's backend compute stream as an opaque integer "
                   "handle (0 on CPU). For GPU interop only -- see "
                   "deepity._interop.to_cuda_device_array().")
      .def(
          "_train_step_device",
          [](Deep::FullPCNetwork& self, CudaFloatArray x, CudaFloatArray y, int inference_steps)
          {
            return self.TrainStepDevice(x.data(), x.size(), y.data(), y.size(),
                                        inference_steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("inference_steps") = 1,
          "GPU-interop-only counterpart to train_step(): x/y must already be "
          "device pointers, pre-synchronized against stream_handle (see "
          "deepity._interop.to_cuda_device_array()). Never call this with a "
          "bare tensor -- it will not synchronize anything on its own.")
      .def(
          "_predict_device",
          [](Deep::FullPCNetwork& self, CudaFloatArray x, int inference_steps)
          {
            std::vector<float> result = self.PredictDevice(x.data(), x.size(), inference_steps);
            Deep::FullPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("inference_steps"),
          "GPU-interop-only counterpart to predict(): x must already be a "
          "device pointer, pre-synchronized against stream_handle. Still "
          "returns a host array -- see PredictDevice()'s own docs.")
      .def_prop_ro("batch_size", &Deep::FullPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::FullPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def("get_terminal_layer", &Deep::FullPCNetwork::GetTerminalLayer, nb::rv_policy::reference,
           "Returns the last layer.")
      .def(
          "save_checkpoint",
          [](const Deep::FullPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveCheckpointSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::SaveCheckpoint(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save weights plus optimizer state (Adam/AdamW moments and step counters) so training "
          "can resume exactly. CPU networks only. Raises on any failure.")
      .def(
          "load_checkpoint",
          [](Deep::FullPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::LoadCheckpoint(self, filepath); },
          nb::arg("filepath"),
          "Restore weights and optimizer state from a file written by save_checkpoint(). Raises if "
          "the file is not a checkpoint or does not match this network.")
      .def(
          "save",
          [](const Deep::FullPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0, "Save this network's weights to filepath.")
      .def(
          "load",
          [](Deep::FullPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def("__len__", [](const Deep::FullPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::FullPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [](const Deep::FullPCNetwork& self)
           {
             return "<FullPCNetwork layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           });

  nb::class_<Deep::FullConvPCNetwork>(
      m,
      "FullConvPCNetwork",
      "Convolutional analog of FullPCNetwork: every PC variant, each independently "
      "toggleable, off by default so plain defaults reproduce plain conv PC settling.")
      .def("invalidate_captured_graphs", &Deep::FullConvPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::FullConvPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::FullConvPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"cuda\"/\"gpu\").")
      .def(
          "add_layer",
          [](Deep::FullConvPCNetwork& self,
             int in_channels,
             int out_channels,
             int in_height,
             int in_width,
             int kernel_h,
             int kernel_w,
             int stride_h,
             int stride_w,
             int pad_h,
             int pad_w,
             int terminal_size,
             float lr,
             float ir,
             float fl,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv,
             int pool_h,
             int pool_w,
             int pool_stride_h,
             int pool_stride_w)
          {
            self.AddLayer(in_channels,
                          out_channels,
                          in_height,
                          in_width,
                          kernel_h,
                          kernel_w,
                          stride_h,
                          stride_w,
                          pad_h,
                          pad_w,
                          terminal_size,
                          lr,
                          ir,
                          fl,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv),
                          pool_h,
                          pool_w,
                          pool_stride_h,
                          pool_stride_w);
          },
          nb::arg("in_channels"),
          nb::arg("out_channels"),
          nb::arg("in_height"),
          nb::arg("in_width"),
          nb::arg("kernel_h"),
          nb::arg("kernel_w"),
          nb::arg("stride_h") = 1,
          nb::arg("stride_w") = 1,
          nb::arg("pad_h") = 0,
          nb::arg("pad_w") = 0,
          nb::arg("terminal_size") = 0,
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("fl") = 1e-4f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          nb::arg("pool_h") = 1,
          nb::arg("pool_w") = 1,
          nb::arg("pool_stride_h") = 1,
          nb::arg("pool_stride_w") = 1,
          "Add a convolutional layer to the network.")
      .def("set_use_mu_pc_scaling", &Deep::FullConvPCNetwork::SetUseMuPCScaling, nb::arg("enabled"),
           "Enables muPC's full Table 1 parameterization. Must be called "
           "before compile() and before randomize_weights(). OFF by default.")
      .def("set_use_pcx_init", &Deep::FullConvPCNetwork::SetUsePCXInit, nb::arg("enabled"),
           "Enables PCX's own init (uniform +-1/sqrt(fan_in)), in place of "
           "Kaiming-normal. Call before randomize_weights(). OFF by default.")
      .def("save",
           &Deep::FullConvPCNetwork::Save,
           "Saves every layer's weights and Adam moments to a single safetensors-format "
           "file, for checkpoint/resume.",
           nb::arg("filepath"))
      .def("load",
           &Deep::FullConvPCNetwork::Load,
           "Loads weights and Adam moments previously written by save() into this "
           "(already-compiled) network.",
           nb::arg("filepath"))
      .def("set_use_residual_connections",
           &Deep::FullConvPCNetwork::SetUseResidualConnections,
           nb::arg("enabled"),
           "Enables a skip connection on every middle hidden layer. Must be "
           "called before compile(). OFF by default.")
      .def("set_use_ipc", &Deep::FullConvPCNetwork::SetUseIPC, nb::arg("enabled"),
           "Enables incremental PC: update_weights() runs every settling "
           "step instead of once after settling completes. OFF by default.")
      .def("set_use_epc", &Deep::FullConvPCNetwork::SetUseEPC, nb::arg("enabled"),
           "Enables error-based PC: each settling step becomes one full "
           "forward+backward sweep through every hidden layer, instead of "
           "the usual one-hop local message. OFF by default.")
      .def("set_use_momentum",
           &Deep::FullConvPCNetwork::SetUseMomentum,
           nb::arg("enabled"),
           nb::arg("beta") = 0.9f,
           "Enables momentum (inertial) settling on every layer. OFF by default.")
      .def(
          "set_use_cross_entropy", &Deep::FullConvPCNetwork::SetUseCrossEntropy, nb::arg("enabled"),
          "Enables softmax cross-entropy energy on the terminal layer only "
          "(plain Gaussian energy everywhere else). OFF by default.")
      .def("compile", &Deep::FullConvPCNetwork::Compile,
           "Loads all layers into one contiguous block of memory. Also "
           "applies set_use_mu_pc_scaling()/set_use_residual_connections()'s "
           "effects, if either was enabled beforehand.")
      .def(
          "randomize_weights",
          [](Deep::FullConvPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def("reset_state", &Deep::FullConvPCNetwork::ResetState,
           "Resets the beliefs z on every layer.")
      .def(
          "clamp_input",
          [](Deep::FullConvPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("project_forward", &Deep::FullConvPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.")
      .def("calculate_terminal_error", &Deep::FullConvPCNetwork::CalculateTerminalError,
           "Computes the terminal layer's error/energy against its clamped target.")
      .def("direct_feedback_update", &Deep::FullConvPCNetwork::DirectFeedbackUpdate,
           "Perturbs every layer's W using the layer above's Psi and the "
           "terminal layer's error, the DFA phase, run once per batch "
           "before settling begins.")
      .def("step", &Deep::FullConvPCNetwork::Step,
           "Runs one settling step (calculate_state + update_state) on every layer.")
      .def("set_center_weights", &Deep::FullConvPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &Deep::FullConvPCNetwork::UpdateWeights,
           "Applies weight updates to every layer.")
      .def(
          "set_optimizer",
          [](Deep::FullConvPCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the forward weights W: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def(
          "set_psi_optimizer",
          [](Deep::FullConvPCNetwork& self, const std::string& opt)
          {
            self.SetPsiOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer used for the feedback weights Psi: \"SGD\", \"ADAM\", or \"ADAMW\".")
      .def("set_learning_rate", &Deep::FullConvPCNetwork::SetLearningRate, nb::arg("lr"),
           "Sets the learning rate for the forward weights W, on every layer.")
      .def("set_feedback_rate", &Deep::FullConvPCNetwork::SetFeedbackRate, nb::arg("fl"),
           "Sets the learning rate for the feedback weights Psi, on every layer.")
      .def("set_inference_rate", &Deep::FullConvPCNetwork::SetInferenceRate, nb::arg("ir"),
           "Sets the inference rate (Euler integration step size), on every layer.")
      .def("set_adam_epsilon", &Deep::FullConvPCNetwork::SetAdamEpsilon, nb::arg("eps"),
           "Sets the Adam optimizer's numerical-stability epsilon, on every layer.")
      .def(
          "train_step",
          [](Deep::FullConvPCNetwork& self,
             FloatArray x,
             FloatArray y,
             int inference_steps,
             bool computeEnergy)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            return self.TrainStep(xvec, yvec, inference_steps, computeEnergy);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("inference_steps") = 1,
          nb::arg("computeEnergy") = true,
          "Runs one training step on a single batch: a direct feedback "
          "alignment update, then settling for `inference_steps` "
          "iterations before updating weights. Skipping energy computation "
          "(computeEnergy=False) saves a little time when the caller "
          "doesn't need the returned value.\n"
          "@return The final settling step's total energy, before weight "
          "updates (0 if computeEnergy is False).")
      .def(
          "get_all_layer_diagnostics",
          [](Deep::FullConvPCNetwork& self)
          {
            std::vector<float> stats = self.GetAllLayerDiagnostics();
            return CopyToNewArray(stats.data(), {self.GetLayers().size(), (size_t)4});
          },
          "Each layer's [error mean, error RMS, weight norm, dead-mu fraction] as a 2D "
          "[layer, stat] array, read from whatever TrainStep() last left in that layer's "
          "buffers -- call right after train_step() to see the state that drove it.")
      .def(
          "predict",
          [](Deep::FullConvPCNetwork& self, FloatArray x, int inference_steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> result = self.Predict(xvec, inference_steps);
            Deep::FullConvPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("inference_steps"),
          "Forward prediction: clamp input, settle for `inference_steps` "
          "iterations with no DFA perturbation and no target clamped.\n"
          "@return The terminal layer's beliefs.")
      .def_prop_ro("batch_size", &Deep::FullConvPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::FullConvPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def("get_terminal_layer",
           &Deep::FullConvPCNetwork::GetTerminalLayer,
           nb::rv_policy::reference,
           "Returns the last layer.")
      .def(
          "save",
          [](const Deep::FullConvPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0,
          "Save this network's weights to filepath. Safe on a CUDA-device network -- syncs "
          "device-resident parameters to host before writing.")
      .def(
          "load",
          [](Deep::FullConvPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch. Safe on a CUDA-device network -- pushes loaded weights back to device.")
      .def("__len__", [](const Deep::FullConvPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::FullConvPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [](const Deep::FullConvPCNetwork& self)
           {
             return "<FullConvPCNetwork layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           });

  nb::class_<Deep::ConvPCNetwork>(m, "ConvPCNetwork", "Convolutional Predictive Coding Network.")
      .def("invalidate_captured_graphs", &Deep::ConvPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::ConvPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::ConvPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size, on the given device.")
      .def(
          "add_layer",
          [](Deep::ConvPCNetwork& self,
             int in_channels,
             int out_channels,
             int in_height,
             int in_width,
             int kernel_h,
             int kernel_w,
             int stride_h,
             int stride_w,
             int pad_h,
             int pad_w,
             float lr,
             float ir,
             float pr,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(in_channels,
                          out_channels,
                          in_height,
                          in_width,
                          kernel_h,
                          kernel_w,
                          stride_h,
                          stride_w,
                          pad_h,
                          pad_w,
                          lr,
                          ir,
                          pr,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("in_channels"),
          nb::arg("out_channels"),
          nb::arg("in_height"),
          nb::arg("in_width"),
          nb::arg("kernel_h"),
          nb::arg("kernel_w"),
          nb::arg("stride_h") = 1,
          nb::arg("stride_w") = 1,
          nb::arg("pad_h") = 0,
          nb::arg("pad_w") = 0,
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("pr") = 0.0f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a convolutional layer to the network.")
      .def("compile", &Deep::ConvPCNetwork::Compile, "Compiles all layers into a contiguous block.")
      .def(
          "randomize_weights",
          [](Deep::ConvPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def(
          "clamp_input",
          [](Deep::ConvPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("calculate_state", &Deep::ConvPCNetwork::CalculateState, "Compute the total network energy.")
      .def("update_state", &Deep::ConvPCNetwork::UpdateState, "Run one inference step.")
      .def("set_use_cross_entropy", &Deep::ConvPCNetwork::SetUseCrossEntropy, nb::arg("enabled"),
           "Uses softmax cross-entropy error on the terminal layer only. OFF by default.")
      .def("set_center_weights", &Deep::ConvPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &Deep::ConvPCNetwork::UpdateWeights, "Apply weight updates to every layer.")
      .def("update_precision", &Deep::ConvPCNetwork::UpdatePrecision,
           "Apply precision updates to every layer.")
      .def("reset_state", &Deep::ConvPCNetwork::ResetState, "Resets the beliefs z on every layer.")
      .def(
          "train_step",
          [](Deep::ConvPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Runs one training step on a single batch, settling for `steps` "
          "iterations before updating weights.\n"
          "@return Total settling energy accumulated over `steps`.")
      .def(
          "predict",
          [](Deep::ConvPCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, steps);
            Deep::ConvPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Run inference on `x`, settling for `steps` iterations.\n"
          "@return The terminal layer's beliefs.")
      .def("get_terminal_layer", &Deep::ConvPCNetwork::GetTerminalLayer, nb::rv_policy::reference,
           "Returns the last layer.")
      .def_prop_ro("batch_size", &Deep::ConvPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::ConvPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def(
          "save",
          [](const Deep::ConvPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0, "Save this network's weights to filepath.")
      .def(
          "load",
          [](Deep::ConvPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def("__len__", [](const Deep::ConvPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::ConvPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [](const Deep::ConvPCNetwork& self)
           {
             return "<ConvPCNetwork layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           })
      .def(
          "train_step_with_projection",
          [](Deep::ConvPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStepWithProjection(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Same as train_step(), but initializes every layer's beliefs via "
          "a forward projection pass first.")
      .def(
          "predict_with_projection",
          [](Deep::ConvPCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            return self.PredictWithProjection(xvec, steps);
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Same as predict(), but initializes every layer's beliefs via a "
          "forward projection pass first.")
      .def("project_forward", &Deep::ConvPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.");

  nb::class_<Deep::SimpleConvPCNetwork>(m,
                                        "SimpleConvPCNetwork",
                                        "Convolutional Predictive Coding Network built from "
                                        "SimpleConvPCLayers (precision-free, AdamW-capable).")
      .def("invalidate_captured_graphs", &Deep::SimpleConvPCNetwork::InvalidateCapturedGraphs,
           "Makes the next train_step()/predict() record their CUDA graphs again. Call after "
           "changing a rate, lambda or the optimizer by hand. No-op on CPU.")
      .def(
          "__init__",
          [](Deep::SimpleConvPCNetwork* self, int batch_size, const std::string& device)
          {
            Deep::DeviceType dt = (device == "cuda" || device == "gpu")
                                      ? Deep::DeviceType::DEVICE_GPU
                                      : Deep::DeviceType::DEVICE_CPU;
            new (self) Deep::SimpleConvPCNetwork(batch_size, dt);
          },
          nb::arg("batch_size"),
          nb::arg("device") = "cpu",
          "Construct a network with a fixed batch size and device (\"cpu\" or \"gpu\").")
      .def(
          "add_layer",
          [](Deep::SimpleConvPCNetwork& self,
             int in_channels,
             int out_channels,
             int in_height,
             int in_width,
             int kernel_h,
             int kernel_w,
             int stride_h,
             int stride_w,
             int pad_h,
             int pad_w,
             float lr,
             float ir,
             float lmbda,
             const std::string& activation,
             const std::string& activation_deriv)
          {
            self.AddLayer(in_channels,
                          out_channels,
                          in_height,
                          in_width,
                          kernel_h,
                          kernel_w,
                          stride_h,
                          stride_w,
                          pad_h,
                          pad_w,
                          lr,
                          ir,
                          lmbda,
                          resolveActEnum(activation),
                          resolveActEnum(activation_deriv));
          },
          nb::arg("in_channels"),
          nb::arg("out_channels"),
          nb::arg("in_height"),
          nb::arg("in_width"),
          nb::arg("kernel_h"),
          nb::arg("kernel_w"),
          nb::arg("stride_h") = 1,
          nb::arg("stride_w") = 1,
          nb::arg("pad_h") = 0,
          nb::arg("pad_w") = 0,
          nb::arg("lr") = 1e-6f,
          nb::arg("ir") = 0.1f,
          nb::arg("lmbda") = 1e-2f,
          nb::arg("activation") = "relu",
          nb::arg("activation_deriv") = "drelu",
          "Add a convolutional layer to the network.")
      .def(
          "set_optimizer",
          [](Deep::SimpleConvPCNetwork& self, const std::string& opt)
          {
            self.SetOptimizer(ParseOptimizer(opt));
          },
          nb::arg("optimizer"),
          "Sets the optimizer: ADAM, ADAMW, or SGD. Call BEFORE compile().")
      .def("compile",
           &Deep::SimpleConvPCNetwork::Compile,
           "Compiles all layers into a contiguous block.")
      .def(
          "randomize_weights",
          [](Deep::SimpleConvPCNetwork& self,
             std::optional<uint32_t>
                 seed,
             const std::string& distribution)
          {
            std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                                : std::mt19937(std::random_device{}());
            self.RandomizeWeights(rng, distribution.c_str());
          },
          nb::arg("seed") = nb::none(),
          nb::arg("distribution") = "normal",
          "Randomizes every layer's weights (and biases) in place. `seed` "
          "gives a reproducible run (None uses a nondeterministic seed); "
          "`distribution` is \"normal\", \"normal(mean,std)\" or \"uniform(min,max)\"; anything else raises ValueError.")
      .def(
          "clamp_input",
          [](Deep::SimpleConvPCNetwork& self, FloatArray input)
          {
            std::vector<float> values(input.data(), input.data() + input.size());
            self.Clamp(values);
          },
          nb::arg("input"),
          "Clamp the first (input) layer to the supplied, flattened batch.")
      .def("calculate_state", &Deep::SimpleConvPCNetwork::CalculateState,
           "Compute the total network energy.")
      .def("update_state", &Deep::SimpleConvPCNetwork::UpdateState, "Run one inference step.")
      .def("set_use_cross_entropy", &Deep::SimpleConvPCNetwork::SetUseCrossEntropy, nb::arg("enabled"),
           "Uses softmax cross-entropy error on the terminal layer only. OFF by default.")
      .def("set_center_weights", &Deep::SimpleConvPCNetwork::SetCenterWeights, nb::arg("enabled"),
           "Re-centers each layer's W rows after every weight update.")
      .def("update_weights", &Deep::SimpleConvPCNetwork::UpdateWeights,
           "Apply weight updates to every layer.")
      .def("reset_state", &Deep::SimpleConvPCNetwork::ResetState,
           "Resets the beliefs z on every layer.")
      .def(
          "train_step",
          [](Deep::SimpleConvPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStep(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Runs one training step on a single batch, settling for `steps` "
          "iterations before updating weights.\n"
          "@return Total settling energy accumulated over `steps`.")
      .def(
          "predict",
          [](Deep::SimpleConvPCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            std::vector<float> result = self.Predict(xvec, steps);
            Deep::SimpleConvPCLayer* terminal = self.GetTerminalLayer();
            return CopyToNewArray(
                result.data(),
                {(size_t)terminal->GetBatchSize(), (size_t)terminal->GetInputSize()});
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Run inference on `x`, settling for `steps` iterations.\n"
          "@return The terminal layer's beliefs.")
      .def("get_terminal_layer",
           &Deep::SimpleConvPCNetwork::GetTerminalLayer,
           nb::rv_policy::reference,
           "Returns the last layer.")
      .def_prop_ro("batch_size", &Deep::SimpleConvPCNetwork::GetBatchSize,
                   "Number of samples processed per call.")
      .def_prop_ro("layers",
                   [](Deep::SimpleConvPCNetwork& self)
                   {
                     nb::list result;
                     for (auto& layer : self.GetLayers())
                       result.append(nb::cast(layer.get(), nb::rv_policy::reference));
                     return result;
                   },
                   "List of layer objects owned by the network.")
      .def(
          "save",
          [](const Deep::SimpleConvPCNetwork& self, const std::string& filepath,
             const std::map<std::string, std::string>& metadata, uint64_t maxShardBytes)
          { return maxShardBytes > 0 ? Deep::ModelIO::SaveSharded(self, filepath, maxShardBytes, metadata)
                                      : Deep::ModelIO::Save(self, filepath, metadata); },
          nb::arg("filepath"), nb::arg("metadata") = std::map<std::string, std::string>{}, nb::arg("max_shard_bytes") = 0, "Save this network's weights to filepath.")
      .def(
          "load",
          [](Deep::SimpleConvPCNetwork& self, const std::string& filepath)
          { return Deep::ModelIO::Load(self, filepath); },
          nb::arg("filepath"),
          "Load weights from filepath into this already-compiled network; raises on a dtype "
          "mismatch.")
      .def("__len__", [](const Deep::SimpleConvPCNetwork& self) { return self.GetLayers().size(); })
      .def(
          "__getitem__",
          [](Deep::SimpleConvPCNetwork& self, std::ptrdiff_t index)
          {
            auto& layers = self.GetLayers();
            if (index < 0)
              index += static_cast<std::ptrdiff_t>(layers.size());
            if (index < 0 || index >= static_cast<std::ptrdiff_t>(layers.size()))
              throw nb::index_error();
            return layers[index].get();
          },
          nb::rv_policy::reference_internal)
      .def("__repr__",
           [](const Deep::SimpleConvPCNetwork& self)
           {
             return "<SimpleConvPCNetwork layers=" + std::to_string(self.GetLayers().size()) +
                    " batch_size=" + std::to_string(self.GetBatchSize()) + ">";
           })
      .def(
          "train_step_with_projection",
          [](Deep::SimpleConvPCNetwork& self, FloatArray x, FloatArray y, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            std::vector<float> yvec(y.data(), y.data() + y.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            RequireLayerSize("y", yvec.size(), *self.GetTerminalLayer());
            return self.TrainStepWithProjection(xvec, yvec, steps);
          },
          nb::arg("x"),
          nb::arg("y"),
          nb::arg("steps"),
          "Same as train_step(), but initializes every layer's beliefs via "
          "a forward projection pass first.")
      .def(
          "predict_with_projection",
          [](Deep::SimpleConvPCNetwork& self, FloatArray x, int steps)
          {
            std::vector<float> xvec(x.data(), x.data() + x.size());
            RequireLayerSize("x", xvec.size(), *self.GetLayers().front());
            return self.PredictWithProjection(xvec, steps);
          },
          nb::arg("x"),
          nb::arg("steps"),
          "Same as predict(), but initializes every layer's beliefs via a "
          "forward projection pass first.")
      .def("project_forward", &Deep::SimpleConvPCNetwork::ProjectForward,
           "Seeds hidden layers from a genuine forward pass through current "
           "weights, instead of zero-init. Call after clamp_input(), before "
           "the settling loop.");

  BindModelFiles<Deep::DiscriminativePCNetwork>(m, "DiscriminativePCNetwork");
  BindModelFiles<Deep::SimplePCNetwork>(m, "SimplePCNetwork");
  BindModelFiles<Deep::GaussSeidelPCNetwork>(m, "GaussSeidelPCNetwork");
  BindModelFiles<Deep::ConvPCNetwork>(m, "ConvPCNetwork");
  BindModelFiles<Deep::SimpleConvPCNetwork>(m, "SimpleConvPCNetwork");

  BindFullPCNetworkT<float, float>(m, "FullPCNetwork_f32");
  BindFullPCNetworkT<double, double>(m, "FullPCNetwork_f64");
  BindFullPCNetworkT<Deep::Fp4E2M1Value, float>(m, "FullPCNetwork_fp4_e2m1");
  BindFullPCNetworkT<Deep::Posit4_0Value, float>(m, "FullPCNetwork_posit4_0");
  BindFullPCNetworkT<Deep::Posit4_1Value, float>(m, "FullPCNetwork_posit4_1");
  BindFullPCNetworkT<Deep::Posit4_2Value, float>(m, "FullPCNetwork_posit4_2");
}
