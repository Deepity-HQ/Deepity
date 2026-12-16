/**
 * @file tCUDAErrorPropagationVerify.cpp
 * @brief A failed CUDA call must surface as std::runtime_error at the next Synchronize() or
 * CopyToHost() instead of passing silently (#102). Failures are forced with a bogus device
 * pointer, which cudaMemcpy rejects with cudaErrorInvalidValue and leaves the context usable.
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
  float* bogus = reinterpret_cast<float*>(static_cast<uintptr_t>(0x10));
  std::vector<float> host(16, 1.0f);
  float* dev = gpu->Allocate(16);

  gpu->CopyFromHost(dev, host.data(), 16);
  Check(!Throws([&] { gpu->Synchronize(); }), "healthy copy does not throw");

  gpu->CopyFromHost(bogus, host.data(), 16);
  Check(Throws([&] { gpu->Synchronize(); }), "failed CopyFromHost throws at Synchronize()");
  Check(!Throws([&] { gpu->Synchronize(); }), "the error is reported once");

  Check(Throws([&] { gpu->CopyToHost(host.data(), bogus, 16); }), "failed CopyToHost throws");

  gpu->CopyFromHost(bogus, host.data(), 16);
  Check(Throws([&] { gpu->CopyToHost(host.data(), dev, 16); }),
        "an earlier recorded error throws at the next CopyToHost");

  gpu->CopyFromHost(dev, host.data(), 16);
  Check(!Throws([&] { gpu->CopyToHost(host.data(), dev, 16); }), "backend still works afterwards");

  gpu->Free(dev);
  printf(failures ? "FAILED\n" : "ALL PASSED\n");
  return failures ? 1 : 0;
}
