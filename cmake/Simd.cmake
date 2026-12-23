# --- SLEEF ----------------------------------------------------------
# These are necessary, but don't ask me why
set(SLEEF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_STATIC_TEST_BINS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_QUAD OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_DFT OFF CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_TLFLOAT OFF CACHE BOOL "" FORCE)
set(ENABLE_TLFLOAT OFF CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_FLOAT128 OFF CACHE BOOL "" FORCE)
set(SLEEF_ENFORCE_FLOAT128 OFF CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_MPFR OFF CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_SSL OFF CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_SSE2 ON CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_AVX2 ON CACHE BOOL "" FORCE)
set(SLEEF_ENABLE_AVX512F ON CACHE BOOL "" FORCE)

set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/sleef_install" CACHE PATH "" FORCE)

FetchContent_Declare(
    sleef
    GIT_REPOSITORY https://github.com/shibatch/sleef.git
    GIT_TAG 3.9.0
)

set(CMAKE_REQUIRED_QUIET ON)
FetchContent_MakeAvailable(sleef)
set(CMAKE_REQUIRED_QUIET OFF)

# --- Highway (portable SIMD, runtime dispatch) -----------------------
# Its whole point is compiling multiple per-ISA-target variants of the
# SAME source and picking the best one at runtime, so it deliberately
# does NOT get DEEPITY_TARGET_COMPILE_OPTIONS's hard-pinned -march flag
# (that would force every one of its targets down to the same ISA,
# defeating runtime dispatch entirely) -- same reasoning as SLEEF above.
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

# Highway's FindAtomics probe compiles a std::atomic program and aborts the configure if that fails. x86-64
# always has lock-free 64-bit atomics, so answer it up front instead of letting a toolchain quirk stop the build.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
    set(ATOMICS_LOCK_FREE_INSTRUCTIONS TRUE CACHE INTERNAL "answered by Deepity, x86-64 atomics are lock free")
endif()

FetchContent_Declare(
    highway
    GIT_REPOSITORY https://github.com/google/highway.git
    GIT_TAG 1.4.0
)
FetchContent_MakeAvailable(highway)

# A separate target, deliberately NOT part of DEEPITY_SOURCES: CMake has
# no clean way to "subtract" a target-level compile option from one
# source file within a target, so the Highway-dispatched kernels live in
# their own small static library instead, built without
# DEEPITY_TARGET_COMPILE_OPTIONS's -march pin, then linked into Deepity
# like any other dependency (sleef, hwy itself).
add_library(DeepityHighwayKernels STATIC src/backend/CPUBackendHighway.cpp src/io/Blake3.cpp)
target_include_directories(DeepityHighwayKernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# HWY_TARGET_INCLUDE ("backend/CPUBackendHighway.cpp") must resolve via
# an include search path -- add src/ so it does.
target_include_directories(DeepityHighwayKernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# AVX3_SPR (Sapphire Rapids' AVX512-FP16/AMX target) crashes clang's
# "Early Machine Loop Invariant Code Motion" pass with a SIGSEGV when
# compiling the new f16 promote/demote kernels here, confirmed in CI
# (clang 18.1.3) but not reproducible locally with gcc -- a clang
# codegen bug, not a bug in this file's own code. Highway's own
# "known broken" list only excludes AVX3_SPR for clang < 14, which
# doesn't cover this. Disabling it costs nothing real: every one of
# this file's f16 kernels promotes to float lanes regardless of
# target (no native half-precision ops used anywhere), so the
# fallback to plain AVX3/AVX2 is identical code, just without the
# AVX3_SPR-specific dispatch entry.
set(DEEPITY_HWY_DISABLED HWY_AVX3_SPR)
# Blake3.cpp keeps arrays of Highway vectors, which SVE's sizeless vector types cannot be. Arm builds use
# NEON until that code is restructured.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    string(APPEND DEEPITY_HWY_DISABLED "|HWY_SVE|HWY_SVE2|HWY_SVE_256|HWY_SVE2_128")
endif()
target_compile_definitions(DeepityHighwayKernels PRIVATE "HWY_DISABLED_TARGETS=${DEEPITY_HWY_DISABLED}")
target_link_libraries(DeepityHighwayKernels PUBLIC hwy)
