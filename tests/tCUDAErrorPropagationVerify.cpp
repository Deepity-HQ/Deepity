/**
 * @file tCUDAErrorPropagationVerify.cpp
 * @brief A failed CUDA call must surface as std::runtime_error at the next Synchronize() or
 * CopyToHost() instead of passing silently (#102). The failure is forced with an out-of-memory
 * cudaMalloc, which leaves the context usable.
 */
#include <cstdio>
#include <deepity/backend/Backend.h>
#include <stdexcept>
#include <vector>

using namespace Deep;

static int failures = 0;

static void Check(bool ok, const char* what)
{
  printf("  [%s] %s\n", ok ? "PASSED" : "FAILED", what);
  failures += !ok;
}

template <typename F> static bool Throws(F&& f)
{
  try
  {
    f();
  }
  catch (const std::runtime_error& e)
  {
    printf("    message: %s\n", e.what());
    return true;
  }
  return false;
}

int main()
{
  auto gpu = CreateBackend(DeviceType::DEVICE_GPU);
  std::vector<float> host(16, 1.0f);
  float* dev = gpu->Allocate(16);

  // Asks RandomizeNormal for ~200 GB of curand state, so its cudaMalloc fails with
  // out-of-memory and the context stays usable.
  const size_t hugeN = size_t(1) << 32;

  gpu->CopyFromHost(dev, host.data(), 16);
  Check(!Throws([&] { gpu->Synchronize(); }), "healthy copy does not throw");

  gpu->RandomizeNormal(dev, hugeN, 0.0f, 1.0f, 1u);
  Check(Throws([&] { gpu->Synchronize(); }), "a failed cudaMalloc throws at Synchronize()");
  Check(!Throws([&] { gpu->Synchronize(); }), "the error is reported once");

  gpu->RandomizeNormal(dev, hugeN, 0.0f, 1.0f, 1u);
  Check(Throws([&] { gpu->CopyToHost(host.data(), dev, 16); }),
        "a recorded error throws at the next CopyToHost");

  gpu->CopyFromHost(dev, host.data(), 16);
  Check(!Throws([&] { gpu->CopyToHost(host.data(), dev, 16); }), "backend still works afterwards");
  Check(host[0] == 1.0f, "data round-trips after the error");

  gpu->Free(dev);
  printf(failures ? "FAILED\n" : "ALL PASSED\n");
  return failures ? 1 : 0;
}
