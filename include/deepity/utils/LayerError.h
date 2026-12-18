#pragma once

#include <cstddef>

namespace Deep
{
/// @brief Writes a layer's error against the layer below's prediction `mu`: e = z - mu, or
/// e = z - softmax(mu) when `crossEntropy` is on (the softmax cross-entropy gradient).
/// @param needEnergy Also return the energy: 1/2 |e|^2, or the cross-entropy log-loss. The two are not
/// comparable. Must be false while recording a CUDA graph (the energy is a synchronous readback).
/// @param rowEnergies Scratch of at least batchSize elements, used only by the cross-entropy energy.
/// @return The energy, or 0 when `needEnergy` is false.
template <typename Backend, typename T, typename AccumT>
inline AccumT ComputeLayerError(Backend& backend, bool crossEntropy, bool needEnergy, T* e, const T* z,
                                const T* mu, size_t batchSize, size_t size, AccumT* rowEnergies) noexcept
{
  if (crossEntropy)
  {
    if (needEnergy)
      return backend.ComputeSoftmaxCrossEntropyErrorAndEnergy(e, z, mu, batchSize, size, rowEnergies);
    backend.ComputeSoftmaxCrossEntropyError(e, z, mu, batchSize, size);
    return AccumT(0);
  }
  if (needEnergy)
    return backend.ComputeErrorAndEnergy(e, z, mu, batchSize * size);
  backend.ComputeError(e, z, mu, batchSize * size);
  return AccumT(0);
}
/// @brief With cross-entropy on, the terminal beliefs settle toward probabilities. Predict reports
/// the logits instead: the layer below's prediction mu, copied into the terminal beliefs. Does
/// nothing without cross-entropy. Call only after settling, with at least one settling step.
template <typename Layers, typename Terminal, typename Backend>
inline void ReadOutLogits(const Layers& layers, Terminal* terminal, Backend& backend) noexcept
{
  if (!terminal->GetCrossEntropy())
    return;
  auto* below = layers[layers.size() - 2].get();
  below->ComputeMuOnly();
  backend.Copy(terminal->GetBeliefs(), below->GetMu(), below->GetBatchSize() * below->GetOutputSize());
}
} // namespace Deep
