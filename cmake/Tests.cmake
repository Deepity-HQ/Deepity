# --- Tests -----------------------------------------------------------

option(DEEPITY_BUILD_TESTS "Build test/verification executables" ON)
option(DEEPITY_BUILD_FUZZ "Build the sanitizer-instrumented format fuzz test and (clang) the libFuzzer target" OFF)

# Without this, every add_test() below is silently inert -- ctest reports
# "No tests were found" regardless of how many are registered, since no
# CTestTestfile.cmake is ever generated.
enable_testing()

if(DEEPITY_BUILD_TESTS)
    # Every target added below is appended here, then given the same
    # -march/-mtune (and, on MSVC, the same __AVX2__-style compile-time
    # defs) that Deepity/deepity_ext get, in one loop at the end of this
    # block. These executables pull in Deepity's activation kernels as
    # `static inline` header functions, so each TU recompiles its own
    # copy -- without this, they silently fall back to the compiler's
    # untouched default target (SSE2-only on this toolchain) instead of
    # the arch build.py actually selected, making any benchmark here
    # measure the wrong kernel entirely.
    set(DEEPITY_TEST_TARGETS "")

    # --- Benchmarks (Google Benchmark, BENCHMARK_MAIN() -- perf only, not
    # registered with ctest since they have no pass/fail) -----------------

    if(DEEPITY_BUILD_BENCHMARKS)
        add_executable(ActivationBenchmark tests/tActivations.cpp)
        target_link_libraries(ActivationBenchmark PRIVATE Deepity benchmark::benchmark)
        set_target_properties(ActivationBenchmark PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS ActivationBenchmark)
    endif()

    add_executable(PCNBenchmark tests/tBenchmark.cpp)
    target_link_libraries(PCNBenchmark PRIVATE Deepity)
    set_target_properties(PCNBenchmark PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    list(APPEND DEEPITY_TEST_TARGETS PCNBenchmark)

    if(DEEPITY_BUILD_BENCHMARKS)
        add_executable(GflopsBenchmark tests/tGflopsBenchmark.cpp)
        target_link_libraries(GflopsBenchmark PRIVATE Deepity benchmark::benchmark)
        set_target_properties(GflopsBenchmark PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS GflopsBenchmark)
    endif()

    if(DEEPITY_BUILD_BENCHMARKS)
        add_executable(ReadmeBenchmark tests/tReadme.cpp)
        target_link_libraries(ReadmeBenchmark PRIVATE Deepity benchmark::benchmark)
        set_target_properties(ReadmeBenchmark PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS ReadmeBenchmark)
    endif()

    # --- Correctness verification tests (CPU) -----------------------------
    # The per-layer and per-kernel checks that used to live here were deleted once their
    # port or feature shipped; `git log --diff-filter=D -- tests/` finds them.

    add_executable(ConvDiagnose tests/tConvDiagnose.cpp)
    target_link_libraries(ConvDiagnose PRIVATE Deepity)
    set_target_properties(ConvDiagnose PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME ConvDiagnose COMMAND ConvDiagnose)
    list(APPEND DEEPITY_TEST_TARGETS ConvDiagnose)

    # Weight centering: backend op vs a reference, plus every network type's
    # hidden-layer row means with SetCenterWeights() off vs on.
    add_executable(WeightCenteringVerify tests/tWeightCenteringVerify.cpp)
    target_link_libraries(WeightCenteringVerify PRIVATE Deepity)
    set_target_properties(WeightCenteringVerify PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME WeightCenteringVerify COMMAND WeightCenteringVerify)
    list(APPEND DEEPITY_TEST_TARGETS WeightCenteringVerify)

    add_executable(GraphModelAllocVerify tests/tGraphModelAllocVerify.cpp)
    target_link_libraries(GraphModelAllocVerify PRIVATE Deepity)
    set_target_properties(GraphModelAllocVerify PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME GraphModelAllocVerify COMMAND GraphModelAllocVerify)
    list(APPEND DEEPITY_TEST_TARGETS GraphModelAllocVerify)

    # ModelIO save/load round trip (every W, b and Psi value must survive).
    add_executable(ModelIOVerify tests/tModelIOVerify.cpp)
    target_link_libraries(ModelIOVerify PRIVATE Deepity)
    set_target_properties(ModelIOVerify PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME ModelIOVerify COMMAND ModelIOVerify)
    list(APPEND DEEPITY_TEST_TARGETS ModelIOVerify)

    # Bidirectional PC: gradients vs finite differences, learning, generation, save/load.
    add_executable(BidirectionalPCVerify tests/tBidirectionalPCVerify.cpp)
    target_link_libraries(BidirectionalPCVerify PRIVATE Deepity)
    set_target_properties(BidirectionalPCVerify PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME BidirectionalPCVerify COMMAND BidirectionalPCVerify)
    list(APPEND DEEPITY_TEST_TARGETS BidirectionalPCVerify)

    # Standalone safetensors reader/writer: round trips, validation, golden files.
    add_executable(SafeTensorsVerify tests/tSafeTensorsVerify.cpp)
    target_link_libraries(SafeTensorsVerify PRIVATE Deepity)
    target_compile_definitions(SafeTensorsVerify PRIVATE
        DEEPITY_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    set_target_properties(SafeTensorsVerify PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME SafeTensorsVerify COMMAND SafeTensorsVerify)
    list(APPEND DEEPITY_TEST_TARGETS SafeTensorsVerify)

    add_executable(FormatFuzz tests/tFormatFuzz.cpp)
    target_link_libraries(FormatFuzz PRIVATE Deepity)
    set_target_properties(FormatFuzz PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(NAME FormatFuzz COMMAND FormatFuzz)
    list(APPEND DEEPITY_TEST_TARGETS FormatFuzz)

    # --- Sanitized fuzzing of the file parsers. Off by default. The IO sources are rebuilt
    # --- on their own with ASan+UBSan (not the whole library), so this stays quick.
    if(DEEPITY_BUILD_FUZZ AND NOT MSVC)
        set(DEEPITY_FUZZ_IO_SOURCES
            src/io/SafeTensors.cpp src/io/DType.cpp src/io/MappedFile.cpp src/io/Blake3.cpp)
        set(DEEPITY_SAN_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O1)

        add_executable(FormatFuzzSanitized tests/tFormatFuzz.cpp ${DEEPITY_FUZZ_IO_SOURCES})
        target_include_directories(FormatFuzzSanitized PRIVATE include src)
        target_compile_options(FormatFuzzSanitized PRIVATE ${DEEPITY_SAN_FLAGS})
        target_link_options(FormatFuzzSanitized PRIVATE ${DEEPITY_SAN_FLAGS})
        target_link_libraries(FormatFuzzSanitized PRIVATE hwy)
        set_target_properties(FormatFuzzSanitized PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME FormatFuzzSanitized COMMAND FormatFuzzSanitized)

        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
            add_executable(FuzzFormats tests/fuzz/FuzzFormats.cpp ${DEEPITY_FUZZ_IO_SOURCES})
            target_include_directories(FuzzFormats PRIVATE include src)
            target_compile_options(FuzzFormats PRIVATE -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all -g -O1)
            target_link_options(FuzzFormats PRIVATE -fsanitize=fuzzer,address,undefined)
            target_link_libraries(FuzzFormats PRIVATE hwy)
            set_target_properties(FuzzFormats PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        endif()
    endif()

    # --- Correctness verification tests (CUDA-only: call
    # CreateBackend(DEVICE_GPU), which throws when built without CUDA) -----

    if(DEEPITY_CUDA_ENABLED)
        add_executable(CUDALaunchErrorVerify tests/tCUDALaunchErrorVerify.cpp)
        # Calls the CUDA runtime directly, so it needs the toolkit's headers and library itself.
        target_link_libraries(CUDALaunchErrorVerify PRIVATE Deepity CUDA::cudart)
        set_target_properties(CUDALaunchErrorVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDALaunchErrorVerify)

        add_executable(CUDAErrorPropagationVerify tests/tCUDAErrorPropagationVerify.cpp)
        target_link_libraries(CUDAErrorPropagationVerify PRIVATE Deepity)
        set_target_properties(CUDAErrorPropagationVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        add_test(NAME CUDAErrorPropagationVerify COMMAND CUDAErrorPropagationVerify)
        list(APPEND DEEPITY_TEST_TARGETS CUDAErrorPropagationVerify)

        add_executable(CUDAIntRoundtripVerify tests/tCUDAIntRoundtripVerify.cpp)
        target_link_libraries(CUDAIntRoundtripVerify PRIVATE Deepity)
        set_target_properties(CUDAIntRoundtripVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDAIntRoundtripVerify)

        add_executable(CUDAIncrementCounterVerify tests/tCUDAIncrementCounterVerify.cpp)
        # Calls the CUDA runtime directly, so it needs the toolkit's headers and library itself.
        target_link_libraries(CUDAIncrementCounterVerify PRIVATE Deepity CUDA::cudart)
        set_target_properties(CUDAIncrementCounterVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDAIncrementCounterVerify)

        add_executable(CUDAIncrementCounterSyncVerify tests/tCUDAIncrementCounterSyncVerify.cpp)
        # Calls the CUDA runtime directly, so it needs the toolkit's headers and library itself.
        target_link_libraries(CUDAIncrementCounterSyncVerify PRIVATE Deepity CUDA::cudart)
        set_target_properties(CUDAIncrementCounterSyncVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDAIncrementCounterSyncVerify)

        add_executable(MatMulLargeAsymmetricVerify tests/tMatMulLargeAsymmetricVerify.cpp)
        target_link_libraries(MatMulLargeAsymmetricVerify PRIVATE Deepity)
        set_target_properties(MatMulLargeAsymmetricVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS MatMulLargeAsymmetricVerify)

        add_executable(FullPCNetworkTCudaVerify tests/tFullPCNetworkTCudaVerify.cpp)
        target_link_libraries(FullPCNetworkTCudaVerify PRIVATE Deepity)
        set_target_properties(FullPCNetworkTCudaVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS FullPCNetworkTCudaVerify)

        add_executable(FullPCNetworkTModelIOCudaVerify tests/tFullPCNetworkTModelIOCudaVerify.cpp)
        target_link_libraries(FullPCNetworkTModelIOCudaVerify PRIVATE Deepity)
        set_target_properties(FullPCNetworkTModelIOCudaVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS FullPCNetworkTModelIOCudaVerify)

        add_executable(FullConvPCNetworkModelIOCudaVerify tests/tFullConvPCNetworkModelIOCudaVerify.cpp)
        target_link_libraries(FullConvPCNetworkModelIOCudaVerify PRIVATE Deepity)
        set_target_properties(FullConvPCNetworkModelIOCudaVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS FullConvPCNetworkModelIOCudaVerify)

        add_executable(DirectKPBatchedGPUVerify tests/tDirectKPBatchedGPUVerify.cpp)
        target_link_libraries(DirectKPBatchedGPUVerify PRIVATE Deepity)
        set_target_properties(DirectKPBatchedGPUVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS DirectKPBatchedGPUVerify)

        add_executable(DirectKPPCNetworkDepthScalingVsBP tests/tDirectKPPCNetworkDepthScalingVsBP.cpp)
        # DeepityCUDA directly: this test dynamic_casts CreateBackend()'s
        # result to the concrete CUDABackend (not just the abstract
        # interface), so it needs the real symbol, not just the plugin
        # CUDAPluginLoader.cpp dlopen()s transparently at runtime.
        # CUDABackend.h includes cublas_v2.h, and DeepityCUDA only links the toolkit PRIVATE.
        target_link_libraries(DirectKPPCNetworkDepthScalingVsBP PRIVATE Deepity DeepityCUDA CUDA::cublas CUDA::cudart)
        set_target_properties(DirectKPPCNetworkDepthScalingVsBP PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS DirectKPPCNetworkDepthScalingVsBP)

        add_executable(CUDARandomizeVerify tests/tCUDARandomizeVerify.cpp)
        target_link_libraries(CUDARandomizeVerify PRIVATE Deepity)
        set_target_properties(CUDARandomizeVerify PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDARandomizeVerify)

        # Manual profiling tool, not a pass/fail test -- see its own doc
        # comment. Still CUDA-gated since it calls CreateBackend(DEVICE_GPU).
        add_executable(CUDARandomizeBenchmark tests/tCUDARandomizeBenchmark.cpp)
        # DeepityCUDA directly: see DirectKPPCNetworkDepthScalingVsBP's
        # identical comment above -- this one dynamic_casts to CUDABackend too.
        # CUDABackend.h includes cublas_v2.h, and DeepityCUDA only links the toolkit PRIVATE.
        target_link_libraries(CUDARandomizeBenchmark PRIVATE Deepity DeepityCUDA CUDA::cublas CUDA::cudart)
        set_target_properties(CUDARandomizeBenchmark PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDARandomizeBenchmark)

        # Manual profiling tool, not a pass/fail test -- GPU counterpart of
        # the CPU tBatchedGemmDepthScaling benchmark (issue #74).
        add_executable(CUDABatchedGemmDepthScaling tests/tCUDABatchedGemmDepthScaling.cpp)
        # DeepityCUDA directly: see DirectKPPCNetworkDepthScalingVsBP's
        # identical comment above -- this one dynamic_casts to CUDABackend too.
        # CUDABackend.h includes cublas_v2.h, and DeepityCUDA only links the toolkit PRIVATE.
        target_link_libraries(CUDABatchedGemmDepthScaling PRIVATE Deepity DeepityCUDA CUDA::cublas CUDA::cudart)
        set_target_properties(CUDABatchedGemmDepthScaling PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        list(APPEND DEEPITY_TEST_TARGETS CUDABatchedGemmDepthScaling)
    endif()

    # --- Manual profiling tools (no pass/fail; not registered with ctest) -

    add_executable(DiscriminativeNetworkProfile tests/tDiscriminativeNetworkProfile.cpp)
    target_link_libraries(DiscriminativeNetworkProfile PRIVATE Deepity)
    set_target_properties(DiscriminativeNetworkProfile PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    list(APPEND DEEPITY_TEST_TARGETS DiscriminativeNetworkProfile)

    add_executable(SimpleNetworkProfile tests/tSimpleNetworkProfile.cpp)
    target_link_libraries(SimpleNetworkProfile PRIVATE Deepity)
    set_target_properties(SimpleNetworkProfile PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    list(APPEND DEEPITY_TEST_TARGETS SimpleNetworkProfile)

    # Same arch/SIMD flags as Deepity/deepity_ext (see the comment at the
    # top of this block) -- without this, every target above silently
    # compiles Deepity's header-only kernels against the compiler's
    # untouched default ISA instead of whatever build.py selected.
    foreach(DEEPITY_TEST_TARGET ${DEEPITY_TEST_TARGETS})
        if(DEEPITY_TARGET_COMPILE_OPTIONS)
            target_compile_options(${DEEPITY_TEST_TARGET} PRIVATE ${DEEPITY_TARGET_COMPILE_OPTIONS})
        endif()
        if(DEEPITY_TARGET_COMPILE_DEFS)
            target_compile_definitions(${DEEPITY_TEST_TARGET} PRIVATE ${DEEPITY_TARGET_COMPILE_DEFS})
        endif()
    endforeach()
endif()
