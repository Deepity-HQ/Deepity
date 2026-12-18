#pragma once
#include <cstddef>
#include <cstdint>

/**
 * @file ChunkSeed.h
 * @brief Seeds for random fills that must not depend on the thread count.
 */

namespace Deep
{
/// @brief Elements per random-fill chunk. Fixed, so the same seed fills a buffer with the same values
/// however many threads run the chunks.
constexpr size_t kRandomChunk = 4096;

/// @brief A well-mixed seed for chunk `chunk` of a fill seeded with `seed` (splitmix64 finalizer).
inline uint32_t ChunkSeed(uint32_t seed, size_t chunk) noexcept
{
  uint64_t z = (uint64_t(seed) << 32) + 0x9E3779B97F4A7C15ull * (uint64_t(chunk) + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return uint32_t((z ^ (z >> 31)) >> 16);
}
} // namespace Deep
