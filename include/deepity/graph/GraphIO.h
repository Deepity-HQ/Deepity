#pragma once
#include <deepity/graph/GraphModel.h>
#include <memory>
#include <string>

/**
 * @file GraphIO.h
 * @brief One safetensors file that runs a GraphModel and, when saved trainable, also continues its
 * training. A file saved run-only holds the graph and its weights, nothing a rule needs.
 */

namespace Deep::graph
{
/// @brief The spec as JSON. With `training` false the rules, periodic jobs and the params only they
/// use are left out.
std::string SpecToJson(const GraphSpec& spec, bool training);
/// @throws std::invalid_argument when the text is not a spec this build understands.
GraphSpec SpecFromJson(const std::string& text);

/// @brief Writes the model, with its current scalar values. A trainable file also stores the rules,
/// optimizer buffers, step counters and the step count.
void SaveModel(const GraphModel& model, const std::string& path, bool trainable);

/// @brief Reads a file written by SaveModel and builds the model for `batchSize`.
/// @throws std::runtime_error when the file is damaged, was edited, or does not match its graph, and
/// std::invalid_argument when it names a rule this build has not registered.
std::unique_ptr<GraphModel> LoadModel(const std::string& path, size_t batchSize,
                                      DeviceType device = DeviceType::DEVICE_CPU);
} // namespace Deep::graph
