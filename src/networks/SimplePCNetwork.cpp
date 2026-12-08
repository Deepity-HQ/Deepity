#include <deepity/utils/DenormalGuard.h>
#include <deepity/utils/RandomizeDistribution.h>
#include <deepity/backend/CPUBackend.h>
#include <deepity/networks/SimplePCNetwork.h>
#include <iostream>
#include <omp.h>

namespace Deep
{
SimplePCNetwork::SimplePCNetwork(int batchSize, DeviceType device)
    : device(device)
    , batchSize(batchSize)
{
  backend = CreateBackend(device);
}

void SimplePCNetwork::AddLayer(int size, int nextSize, float lr, float ir, float lmbda,
                               void (*act)(float*, size_t), void (*dAct)(float*, size_t, bool))
{
  std::unique_ptr<SimplePCLayer> l = std::make_unique<SimplePCLayer>(
      size, nextSize, batchSize, lr, ir, lmbda, act, dAct, backend.get());

  if (!layers.empty())
  {
    layers.back()->SetLayerAbove(l.get());
    l->SetLayerBelow(layers.back().get());
  }
  layers.push_back(std::move(l));
}

void SimplePCNetwork::AddLayer(int size, int nextSize, float lr, float ir, float lmbda,
                               ActivationType aType, ActivationType dType)
{
  std::unique_ptr<SimplePCLayer> l = std::make_unique<SimplePCLayer>(
      size, nextSize, batchSize, lr, ir, lmbda, aType, dType, backend.get());

  if (!layers.empty())
  {
    layers.back()->SetLayerAbove(l.get());
    l->SetLayerBelow(layers.back().get());
  }
  layers.push_back(std::move(l));
}

void SimplePCNetwork::RandomizeWeights(std::mt19937& rng, const char* distribution)
{
  ValidateDistribution(distribution);
  for (auto& l : layers)
    l->RandomizeWeights(rng, distribution);
}

void SimplePCNetwork::ResetState() noexcept
{
  for (auto& l : layers)
    l->ResetState();
}

void SimplePCNetwork::Clamp(const std::vector<float>& input)
{
  layers.front()->ClampState(input);
}

float SimplePCNetwork::CalculateState(bool needEnergy)
{
  float e = 0.0f;
  for (size_t i = 0; i < layers.size(); i++)
    e += layers[i]->CalculateState(needEnergy);
  return needEnergy ? e : 0.0f;
}

void SimplePCNetwork::UpdateState()
{
  for (auto& l : layers)
    l->UpdateState();
}

void SimplePCNetwork::UpdateWeights()
{
  for (size_t i = 0; i + 1 < layers.size(); i++)
    layers[i]->UpdateWeights();
  if (centerWeights)
    for (size_t i = 0; i + 1 < layers.size(); ++i)
      layers[i]->CenterWeights();
}

float SimplePCNetwork::TrainStep(const std::vector<float>& x, const std::vector<float>& y,
                                 int inferenceSteps)
{
  DenormalGuard denormals;
  ResetState();
  Clamp(x);
  GetTerminalLayer()->ClampState(y);

  // The energy is read on the last settling step, so the weights learn from the same errors as in
  // FullPCNetwork and DiscriminativePCNetwork instead of a refreshed set.
  float finalEnergy = 0.0f;
  for (int t = 0; t < inferenceSteps; t++)
  {
    const float energy = CalculateState(t + 1 == inferenceSteps);
    if (t + 1 == inferenceSteps)
      finalEnergy = energy;
    UpdateState();
  }

  UpdateWeights();
  GetTerminalLayer()->UnclampState();

  return finalEnergy;
}

std::vector<float> SimplePCNetwork::Predict(const std::vector<float>& x, int inferenceSteps)
{
  DenormalGuard denormals;
  ResetState();
  Clamp(x);

  auto settle = [&]()
  {
    for (int t = 0; t < inferenceSteps; t++)
    {
      CalculateState(false);
      UpdateState();
    }
    // With cross-entropy the terminal would drift toward probabilities; report the logits it settles to.
    if (inferenceSteps > 0 && GetTerminalLayer()->GetCrossEntropy())
    {
      auto* below = layers[layers.size() - 2].get();
      below->ComputeMuOnly();
      backend->Copy(GetTerminalLayer()->GetBeliefs(), below->GetMu(), below->GetBatchSize() * below->GetOutputSize());
    }
  };

  if (device == DeviceType::DEVICE_GPU)
  {
    if (!plainPredictGraphCaptured || capturedPlainPredictInferenceSteps != inferenceSteps)
    {
      backend->BeginGraphCapture(kPlainPredictGraphSlot);
      settle();
      bool captureOk = backend->EndGraphCapture(kPlainPredictGraphSlot);

      if (captureOk)
      {
        plainPredictGraphCaptured = true;
        capturedPlainPredictInferenceSteps = inferenceSteps;
      }
      else
        std::cerr << "Predict() graph capture failed, falling back to non-graph execution for "
                     "this call.\n";
    }

    if (plainPredictGraphCaptured)
    {
      backend->ReplayGraph(kPlainPredictGraphSlot);
      backend->Synchronize();
    }
    else
    {
      settle();
    }
  }
  else
  {
    settle();
  }

  SimplePCLayer* terminal = GetTerminalLayer();
  const float* beliefs = terminal->GetBeliefs();
  size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

  std::vector<float> result(count);
  backend->CopyToHost(result.data(), beliefs, count);
  return result;
}

void SimplePCNetwork::ProjectForward() noexcept
{
  for (size_t i = 0; i + 1 < layers.size(); ++i)
  {
    layers[i]->ComputeMuOnly();

    if (layers[i + 1]->IsClamped())
      continue; // never overwrite a clamped layer's real target with a forward guess

    const float* mu = layers[i]->GetMu();
    float* nextZ = layers[i + 1]->GetBeliefs();
    size_t n = layers[i]->GetBatchSize() * layers[i]->GetOutputSize();

    backend->Copy(nextZ, mu, n);
  }
}

float SimplePCNetwork::TrainStepWithProjection(const std::vector<float>& x,
                                               const std::vector<float>& y, int inferenceSteps,
                                               bool computeEnergy)
{
  DenormalGuard denormals;
  ResetState();
  Clamp(x);
  GetTerminalLayer()->ClampState(y);

  if (device == DeviceType::DEVICE_GPU)
  {
    if (!graphCaptured || capturedInferenceSteps != inferenceSteps)
    {
      backend->BeginGraphCapture();
      ProjectForward();
      for (int t = 0; t < inferenceSteps; ++t)
      {
        CalculateState(false);
        UpdateState();
      }
      UpdateWeights();
      bool captureOk = backend->EndGraphCapture();

      if (captureOk)
      {
        graphCaptured = true;
        capturedInferenceSteps = inferenceSteps;

        // The recording pass above just ran this settling loop
        // as real C++, leaving muCacheValid=true behind for any
        // clamped layer it touched last; nothing resets that
        // before the fresh energy read below, which would
        // otherwise wrongly reuse mu from before this call's
        // own weight update (see ConvPCNetwork::TrainStep()'s
        // identical bug).
        for (auto& l : layers)
          l->InvalidateMuCache();
      }
      else
      {
        std::cerr << "Graph capture failed, falling back to non-graph execution for this call.\n";
      }
    }

    if (graphCaptured)
    {
      backend->ReplayGraph();
      backend->Synchronize();
    }
    else
    {
      for (int t = 0; t < inferenceSteps; ++t)
      {
        CalculateState(false);
        UpdateState();
      }
      UpdateWeights();
    }
  }
  else
  {
    ProjectForward();
    for (int t = 0; t < inferenceSteps; ++t)
    {
      CalculateState(false);
      UpdateState();
    }
    UpdateWeights();
  }

  float finalEnergy = CalculateState(computeEnergy);
  GetTerminalLayer()->UnclampState();

  return finalEnergy;
}

std::vector<float> SimplePCNetwork::PredictWithProjection(const std::vector<float>& x,
                                                          int inferenceSteps)
{
  DenormalGuard denormals;
  ResetState();
  Clamp(x);
  // ProjectForward() leaves every error at exactly zero, so settling changes nothing.
  inferenceSteps = 0;

  auto settleAndProject = [&]()
  {
    ProjectForward();
    for (int t = 0; t < inferenceSteps; t++)
    {
      CalculateState(false);
      UpdateState();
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
        std::cerr << "PredictWithProjection() graph capture failed, falling back to non-graph "
                     "execution for this call.\n";
    }

    if (predictGraphCaptured)
    {
      backend->ReplayGraph(kPredictGraphSlot);
      // cudaGraphLaunch() only enqueues the replay -- the CopyToHost()
      // below needs it to have actually finished.
      backend->Synchronize();
    }
    else
    {
      settleAndProject();
    }
  }
  else
  {
    settleAndProject();
  }

  SimplePCLayer* terminal = GetTerminalLayer();
  const float* beliefs = terminal->GetBeliefs();
  size_t count = terminal->GetBatchSize() * terminal->GetInputSize();

  std::vector<float> result(count);
  backend->CopyToHost(result.data(), beliefs, count);
  return result;
}

void SimplePCNetwork::SetMuCacheThreshold(float threshold) noexcept
{
  for (auto& l : layers)
    l->SetMuCacheThreshold(threshold);
}

void SimplePCNetwork::Compile()
{
  FlushDenormalsOnWorkers();
  size_t total_floats_needed = 0;
  for (auto& layer : layers)
    total_floats_needed += layer->GetRequiredFloats();

  backend->PrepareForBatchSize(batchSize);

  if (device == DeviceType::DEVICE_CPU)
  {
    cpuArena = std::make_unique<MemoryArena>(total_floats_needed, true);
    for (auto& layer : layers)
      layer->BindMemory(*cpuArena);
  }
#if defined(DEEPITY_USE_CUDA)
  else
  {
    gpuArena = std::make_unique<DeviceMemoryArena>(backend.get(), total_floats_needed);
    for (auto& layer : layers)
      layer->BindMemory(*gpuArena);
  }
#endif
}
} // namespace Deep