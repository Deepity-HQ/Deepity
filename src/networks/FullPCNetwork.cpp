#include <deepity/utils/RandomizeDistribution.h>
#include <algorithm>
#include <cmath>
#include <deepity/networks/FullPCNetwork.h>
#include <deepity/utils/DenormalGuard.h>
#include <deepity/utils/Optimize.h>
#include <iostream>
#include <stdexcept>

namespace Deep
{
FullPCNetwork::FullPCNetwork(int batchSize, DeviceType device)
    : device(device)
    , batchSize(batchSize)
{
  backend = CreateBackend(device);
}

void FullPCNetwork::AddLayer(size_t size, size_t nextSize, size_t terminalSize, float lr, float ir,
                             float fl, float lmbda, ActivationType aType, ActivationType dType)
{
  std::unique_ptr<FullPCLayer> l = std::make_unique<FullPCLayer>(
      size, nextSize, terminalSize, batchSize, lr, ir, fl, lmbda, aType, dType, backend.get());

  if (!layers.empty())
  {
    layers.back()->SetLayerAbove(l.get());
    l->SetLayerBelow(layers.back().get());
  }

  layers.push_back(std::move(l));
}

void FullPCNetwork::RandomizeWeights(std::mt19937& rng, const char* distribution)
{
  ValidateDistribution(distribution);
  for (auto& l : layers)
    l->RandomizeWeights(rng, distribution);
}

void FullPCNetwork::ResetState() noexcept
{
  for (auto& l : layers)
    l->ResetState();
}

void FullPCNetwork::BeginBatch() noexcept
{
  for (auto& l : layers)
    useEPC ? l->ResetState() : l->ResetMomentum();
}

void FullPCNetwork::Clamp(const std::vector<float>& input)
{
  layers.front()->ClampState(input);
}

void FullPCNetwork::ClampDevice(const float* deviceSrc, size_t n)
{
  layers.front()->ClampStateDevice(deviceSrc, n);
}

void FullPCNetwork::ProjectForward() noexcept
{
  // A clamped layer above (the training target) is kept; Predict leaves the terminal free, so it
  // receives mu. Hidden errors stay zero from BeginBatch(), exact because z == mu after this.
  for (size_t i = 0; i + 1 < layers.size(); ++i)
  {
    layers[i]->ComputeMuOnly();
    layers[i]->MarkMuFresh(); // the first CalculateState() reuses this mu

    if (layers[i + 1]->IsClamped())
      continue;

    const float* mu = layers[i]->GetMu();
    float* nextZ = layers[i + 1]->GetBeliefs();
    size_t n = layers[i]->GetBatchSize() * layers[i]->GetOutputSize();

    backend->Copy(nextZ, mu, n);
  }
}

void FullPCNetwork::DirectFeedbackUpdate() noexcept
{
  // Nothing to do (and no refresh to pay for) when feedback is off on every layer.
  if (std::all_of(layers.begin(), layers.end() - 1, [](auto& l) { return l->FeedbackOff(); }))
    return;

  // Refreshes preact against the final z, as UpdateWeights() does. The terminal error used below
  // is the last settling step's, not recomputed.
  for (size_t i = 0; i + 1 < layers.size(); ++i)
    layers[i]->ComputeMuOnly();
  for (size_t i = 0; i < layers.size() - 1; ++i)
    layers[i]->DirectFeedbackUpdate();
}

float FullPCNetwork::CalculateTerminalError() noexcept
{
  return GetTerminalLayer()->CalculateState(false);
}

float FullPCNetwork::Step(bool needEnergy) noexcept
{
  float e = 0.0f;
  for (auto& l : layers)
    e += l->CalculateState(needEnergy);
  for (auto& l : layers)
    l->UpdateState();
  return needEnergy ? e : 0.0f;
}

void FullPCNetwork::EPCStep() noexcept
{
  // Forward sweep, bottom to top: z_i := mu_{i-1} + e_i for each hidden layer, then its own mu.
  // Layer 0 is clamped (mu already valid); the terminal error is the loss gradient the backward
  // sweep starts from.
  layers[0]->ComputeMuOnly();
  for (size_t i = 1; i + 1 < layers.size(); ++i)
  {
    layers[i]->ReconstructBelief();
    layers[i]->ComputeMuOnly();
  }
  GetTerminalLayer()->CalculateState(false);

  // Backward sweep, top to bottom: each layer reads the `adjoint` of the layer above (the FULL
  // gradient chained through every layer, not the one-hop message other modes use) and updates
  // its own error in place.
  const float* adjointAbove = GetTerminalLayer()->GetErrors();
  bool firstHop = true; // see ComputeAdjoint()'s adjointAboveScale docs
  for (int i = (int)layers.size() - 2; i >= 1; --i)
  {
    layers[i]->ComputeAdjoint(adjointAbove, firstHop ? -1.0f : 1.0f);
    firstHop = false;
    layers[i]->UpdateErrorEPC();
    adjointAbove = layers[i]->GetAdjoint();
  }
}

void FullPCNetwork::UpdateWeights() noexcept
{
  // Refreshes preact against the current z: Step()/EPCStep() compute it before UpdateState() moves
  // z, so it would be one settling step stale. The errors e are NOT refreshed on purpose (last
  // settling step's; refreshing was tested: no gain from 5 steps up, worse at 1).
  for (size_t i = 0; i + 1 < layers.size(); ++i)
    layers[i]->ComputeMuOnly();
  for (size_t i = 0; i + 1 < layers.size(); i++)
    layers[i]->UpdateWeights();
  if (centerWeights)
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->CenterWeights();
}

float FullPCNetwork::TrainStep(const std::vector<float>& x, const std::vector<float>& y,
                               int inferenceSteps)
{
  DenormalGuard denormals;
  DynamicThread(batchSize);
  BeginBatch();
  Clamp(x);
  GetTerminalLayer()->ClampState(y);
  return TrainStepSettle(inferenceSteps);
}

float FullPCNetwork::TrainStepDevice(const float* xDevice, size_t xN, const float* yDevice,
                                     size_t yN, int inferenceSteps)
{
  DenormalGuard denormals;
  DynamicThread(batchSize);
  BeginBatch();
  ClampDevice(xDevice, xN);
  GetTerminalLayer()->ClampStateDevice(yDevice, yN);
  return TrainStepSettle(inferenceSteps);
}

float FullPCNetwork::TrainStepSettle(int inferenceSteps)
{
  auto settleStep = [this]()
  {
    if (useEPC)
      EPCStep();
    else
      Step(false);
    if (useIPC)
    {
      UpdateWeights();
      for (auto& l : layers)
        l->InvalidateMuCache();
    }
  };

  if (device == DeviceType::DEVICE_GPU)
  {
    if (!graphCaptured || capturedInferenceSteps != inferenceSteps)
    {
      backend->BeginGraphCapture();
      ProjectForward();
      CalculateTerminalError();
      for (int t = 0; t < inferenceSteps; t++)
        settleStep();
      DirectFeedbackUpdate();
      if (!useIPC)
        UpdateWeights();
      bool captureOk = backend->EndGraphCapture();

      if (captureOk)
      {
        graphCaptured = true;
        capturedInferenceSteps = inferenceSteps;

        // Without useIPC nothing clears a clamped layer's mu-cache after this recording pass, so
        // the next CalculateState() would reuse mu from before this call's weight update (same
        // bug as ConvPCNetwork::TrainStep()).
        for (auto& l : layers)
          l->InvalidateMuCache();
      }
      else
        std::cerr << "Graph capture failed, falling back to non-graph execution for this call.\n";
    }

    if (graphCaptured)
    {
      backend->ReplayGraph();
      // cudaGraphLaunch() only enqueues the replay; see
      // ConvPCNetwork::TrainStep()'s identical comment for why this
      // matters even though same-stream ordering should already cover it.
      backend->Synchronize();
    }
    else
    {
      ProjectForward();
      CalculateTerminalError();
      for (int t = 0; t < inferenceSteps; t++)
        settleStep();
      DirectFeedbackUpdate();
      if (!useIPC)
        UpdateWeights();
    }
  }
  else
  {
    ProjectForward();
    CalculateTerminalError();
    for (int t = 0; t < inferenceSteps; t++)
      settleStep();
    DirectFeedbackUpdate();
    if (!useIPC)
      UpdateWeights();
  }

  float finalEnergy = 0.0f;
  for (auto& l : layers)
    finalEnergy += l->CalculateState(true);

  GetTerminalLayer()->UnclampState();
  return finalEnergy;
}

std::vector<float> FullPCNetwork::Predict(const std::vector<float>& x, int inferenceSteps)
{
  DenormalGuard denormals;
  DynamicThread(batchSize);
  BeginBatch();
  Clamp(x);
  return PredictSettle(inferenceSteps);
}

std::vector<float> FullPCNetwork::PredictDevice(const float* xDevice, size_t xN,
                                                int inferenceSteps)
{
  DenormalGuard denormals;
  DynamicThread(batchSize);
  BeginBatch();
  ClampDevice(xDevice, xN);
  return PredictSettle(inferenceSteps);
}

std::vector<float> FullPCNetwork::PredictSettle(int inferenceSteps)
{
  // ProjectForward() leaves every error at exactly zero, so settling changes nothing and a plain
  // forward pass gives the same bits. Zeroing the count also keeps the graph cache key stable.
  inferenceSteps = 0;
  auto settleStep = [this]()
  {
    if (useEPC)
      EPCStep();
    else
      // false: needEnergy's ComputeErrorAndEnergy() does a synchronous
      // cudaStreamSynchronize() on CUDA, illegal during graph capture
      // -- see TrainStep()'s own settleStep for the same fix.
      Step(false);
  };

  FullPCLayer* terminal = GetTerminalLayer();

  // Pure forward/settling work on what Clamp() just filled: no weight update, no
  // DirectFeedbackUpdate(), no terminal clamp. It has its own graph slot (kPredictGraphSlot) so
  // calling Predict() and TrainStep() every step does not evict each other's graph.
  auto settleAndProject = [&]()
  {
    ProjectForward();
    for (int t = 0; t < inferenceSteps; t++)
      settleStep();
    if (inferenceSteps > 0 && terminal->GetCrossEntropy())
    {
      FullPCLayer* below = layers[layers.size() - 2].get();
      below->ComputeMuOnly();
      size_t n = below->GetBatchSize() * below->GetOutputSize();
      backend->Copy(terminal->GetBeliefs(), below->GetMu(), n);
    }
  };

  if (device == DeviceType::DEVICE_GPU)
  {
    if (!predictGraphCaptured || capturedPredictInferenceSteps != inferenceSteps)
    {
      backend->BeginGraphCapture(kPredictGraphSlot);
      settleAndProject();
      bool captureOk = backend->EndGraphCapture(kPredictGraphSlot);

      if (captureOk)
      {
        predictGraphCaptured = true;
        capturedPredictInferenceSteps = inferenceSteps;
      }
      else
        std::cerr << "Predict() graph capture failed, falling back to non-graph execution for "
                     "this call.\n";
    }

    // Not an else of the block above: on the call that just captured,
    // this replays it immediately so THIS call's output is real, not
    // stale -- see TrainStep()'s identical two-separate-checks pattern.
    if (predictGraphCaptured)
    {
      backend->ReplayGraph(kPredictGraphSlot);
      // cudaGraphLaunch() only enqueues the replay -- the CopyToHost()
      // below needs it to have actually finished.
      backend->Synchronize();
    }
    else
      settleAndProject();
  }
  else
  {
    settleAndProject();
  }

  const float* beliefs = terminal->GetBeliefs();
  size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

  std::vector<float> result(count);
  backend->CopyToHost(result.data(), beliefs, count);
  return result;
}

void FullPCNetwork::Compile()
{
  // terminalSize is passed on every AddLayer(), so check it against the real last layer now.
  // A mismatch made the DFA GEMM in DirectFeedbackUpdate() read past the terminal error buffer
  // and fill W with garbage/inf on the first TrainStep() (reproduced).
  if (!layers.empty() && layers.back()->GetInputSize() != layers.back()->GetTerminalSize())
  {
    throw std::invalid_argument(
        "FullPCNetwork::Compile(): terminalSize (" +
        std::to_string(layers.back()->GetTerminalSize()) +
        ") passed to AddLayer() doesn't match the actual terminal layer's size (" +
        std::to_string(layers.back()->GetInputSize()) + ").");
  }

  // Checked before any memory is allocated, so a throw leaves the network uncompiled.
  if (useResidualConnections)
  {
    for (int l = 2; l <= (int)layers.size() - 2; ++l)
    {
      const FullPCLayer* layer = layers[l - 1].get();
      if (layer->GetInputSize() != layer->GetOutputSize())
      {
        throw std::invalid_argument("FullPCNetwork::Compile(): residual connections require "
                                    "matching width, layer index " +
                                    std::to_string(l - 1) + " has input size " +
                                    std::to_string(layer->GetInputSize()) + " but output size " +
                                    std::to_string(layer->GetOutputSize()) + ".");
      }
    }
  }

  FlushDenormalsOnWorkers();
  size_t total_floats_needed = 0;
  for (auto& layer : layers)
  {
    layer->TrimToActiveFeatures();
    total_floats_needed += layer->GetRequiredFloats();
  }

  if (device == DeviceType::DEVICE_CPU)
  {
    cpuArena = std::make_unique<MemoryArena>(total_floats_needed, false);
    for (auto& layer : layers)
    {
      layer->BindMemory(*cpuArena);
      layer->SetTerminalLayer(layers.back().get());
    }
  }
#if defined(DEEPITY_USE_CUDA)
  else
  {
    backend->PrepareForBatchSize(batchSize);
    gpuArena = std::make_unique<DeviceMemoryArena>(backend.get(), total_floats_needed);
    for (auto& layer : layers)
    {
      layer->BindMemory(*gpuArena);
      layer->SetTerminalLayer(layers.back().get());
    }
  }
#endif

  // muPC scaling and residuals are OFF by default (a=1.0, useResidual=false from the layer
  // constructor), so only act if the network-level toggle was set.
  if (!useMuPCScaling && !useResidualConnections)
    return;

  // L = weight-bearing layers (all but the terminal-only layers.back(), whose nextSize == 0).
  // H = hidden z's (L-1). Same L/H definitions as the muPC prototype, checked by hand against its
  // [784,256,256,10] example.
  const int L = (int)layers.size() - 1;
  const int H = L - 1;

  if (L < 1)
    return;

  if (useMuPCScaling)
  {
    const float d_in = (float)layers[0]->GetInputSize();

    float N;
    if (H > 0)
    {
      N = 0.0f;
      for (int i = 0; i < L - 1; ++i)
        N = std::max(N, (float)layers[i]->GetOutputSize());
    }
    else
    {
      N = (float)layers[L - 1]->GetOutputSize();
    }

    for (int l = 1; l <= L; ++l)
    {
      float a;
      if (l == 1)
        a = std::pow(d_in, -0.5f);
      else if (l == L)
        a = 1.0f / N;
      else
        a = std::pow(N * (float)L, -0.5f);

      layers[l - 1]->SetMuPCScale(a);
      layers[l - 1]->SetMuPCInit(true); // Table 1's other change: b_l = 1
    }
  }

  if (useResidualConnections)
  {
    for (int l = 2; l <= H; ++l)
    {
      layers[l - 1]->SetResidual(true);
    }
  }
}
} // namespace Deep
