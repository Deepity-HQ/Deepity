# --- Optional: Use Google Benchmark -----------------------------------

# Only the three Google Benchmark executables need it. Turning this OFF skips the fetch and its configure-time
# feature probes entirely (a CI job that runs a few tests has no use for them).
option(DEEPITY_BUILD_BENCHMARKS "Fetch Google Benchmark and build the benchmark executables that use it" ON)

if(DEEPITY_BUILD_BENCHMARKS)
    include(FetchContent)
    FetchContent_Declare(
        benchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.1
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    # Google Benchmark defaults this ON and applies -Werror/-pedantic-errors
    # to ITS OWN sources -- on a newer Clang, that turns its (harmless,
    # widely-supported) use of __COUNTER__ into a hard failure under
    # -Wc2y-extensions, since __COUNTER__ isn't standardized until C2y. Not
    # our code, not our warning bar -- just let this dependency build.
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(benchmark)
    # BENCHMARK_ENABLE_WERROR above doesn't cover this: benchmark's own
    # CMakeLists.txt applies -pedantic-errors to itself UNCONDITIONALLY (not
    # gated by that option), which alone is enough to promote the
    # __COUNTER__ diagnostic above to a hard error. A later -Wno-* on the
    # command line overrides an earlier -pedantic-errors for that specific
    # category, so suppress it directly on the already-defined target
    # rather than patching benchmark's vendored source.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
        target_compile_options(benchmark PRIVATE -Wno-c2y-extensions)
        target_compile_options(benchmark_main PRIVATE -Wno-c2y-extensions)
    endif()
endif()
