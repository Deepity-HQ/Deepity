cmake_minimum_required(VERSION 3.26.5)

# Must be set before project() -- CMake only reads this launcher var here.
# No-op if ccache isn't installed.
find_program(DEEPITY_CCACHE_PROGRAM ccache)
if(DEEPITY_CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER "${DEEPITY_CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${DEEPITY_CCACHE_PROGRAM}")
endif()

project(deepity C CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(DEEPITY_ENABLE_CUDA "Build with CUDA support" ON)
option(DEEPITY_USE_CUDNN "Use cuDNN for ConvPCLayer-family convolutions instead of the im2col+GEMM path (CUDA only; falls back automatically if cuDNN isn't found)" ON)
option(DEEPITY_BUILD_PYTHON_BINDINGS "Build the Python bindings target" ON)
# Recommended if on Intel CPUs
option(DEEPITY_USE_MKL "Use Intel MKL instead of OpenBLAS (Intel CPUs only -- MKL has a documented history of deliberately worse performance on non-Intel CPUs via runtime dispatch)" OFF)
# Fuses SimplePCLayer's MatMul + AddBiasBroadcast into one oneDNN
# matmul-with-bias call (CPU only; falls back to the existing
# separate-call path automatically if OFF or oneDNN isn't found). ON by
# default -- this is the GEMM path every benchmark number in the README
# was measured against.
option(DEEPITY_USE_ONEDNN "Use Intel oneDNN for a fused GEMM+bias epilogue, avoiding AddBiasBroadcast's separate memory pass" ON)
# Building oneDNN from source takes ~90 min; ON uses a system package
# (e.g. Fedora's onednn-devel) instead, falling back to source if not
# found. For local dev only -- wheel builds want the static source build.
option(DEEPITY_ONEDNN_SYSTEM "Prefer a system-installed oneDNN (via find_package) over building one from source" OFF)
# AMD ROCm Coming soon...

# These are set automatically in build.py based on --native/distributed/fast
set(DEEPITY_ARCH_FLAGS "-march=x86-64-v3 -mtune=generic" CACHE STRING "Architecture/SIMD flags (e.g., -march=native, -march=x86-64-v2)")
set(DEEPITY_MSVC_ARCH_FLAGS "/arch:AVX2" CACHE STRING "Architecture flags for MSVC (empty = compiler default / most portable)")

# Deliberately NOT applied via add_compile_options() here: that's
# directory-scoped, so it would leak into every FetchContent'd
# third-party target too (SLEEF, Highway, CUTLASS, Benchmark) -- SLEEF
# already builds its own SSE2/AVX2/AVX512 variants internally and
# doesn't want an external -march override forcing one choice, and
# Highway's whole point (runtime dispatch across ISA levels) is defeated
# if its own compiled code is also hard-pinned to one target. Computed
# here, applied via target_compile_options(Deepity PRIVATE ...) once the
# Deepity target exists (same fix this session's own PGO work already
# needed for the identical class of leak).
set(DEEPITY_TARGET_COMPILE_OPTIONS "")
set(DEEPITY_TARGET_COMPILE_DEFS "")

if(MSVC)
    if(DEEPITY_MSVC_ARCH_FLAGS)
        list(APPEND DEEPITY_TARGET_COMPILE_OPTIONS ${DEEPITY_MSVC_ARCH_FLAGS})
    endif()

    if(DEEPITY_MSVC_ARCH_FLAGS MATCHES "AVX512")
        list(APPEND DEEPITY_TARGET_COMPILE_DEFS __SSE2__ __AVX__ __AVX2__ __AVX512F__)
    elseif(DEEPITY_MSVC_ARCH_FLAGS MATCHES "AVX2")
        list(APPEND DEEPITY_TARGET_COMPILE_DEFS __SSE2__ __AVX__ __AVX2__)
    elseif(DEEPITY_MSVC_ARCH_FLAGS MATCHES "AVX")
        list(APPEND DEEPITY_TARGET_COMPILE_DEFS __SSE2__ __AVX__)
    else()
        list(APPEND DEEPITY_TARGET_COMPILE_DEFS __SSE2__)
    endif()
else()
    separate_arguments(ARCH_FLAGS_LIST UNIX_COMMAND ${DEEPITY_ARCH_FLAGS})
    list(APPEND DEEPITY_TARGET_COMPILE_OPTIONS ${ARCH_FLAGS_LIST})
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/PgoLto.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/Dependencies.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/OpenBLAS.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/Simd.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/OneDnn.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/DeepityLibrary.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/CudaPlugin.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/Benchmarks.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/Tests.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/CompilerFlags.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/PythonBindings.cmake)
