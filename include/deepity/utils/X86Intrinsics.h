#pragma once

/**
 * @file X86Intrinsics.h
 * @brief Includes <immintrin.h> on x86 only, so other targets can build the scalar fallbacks.
 */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
