option(DEEPITY_BUILD_TESTS "Build test/verification executables" ON)
option(DEEPITY_BUILD_FUZZ "Build the sanitizer-instrumented format fuzz test and (clang) the libFuzzer target" OFF)

# Without this every add_test() is inert: no CTestTestfile.cmake is generated.
enable_testing()

# deepity_add_test(Name source.cpp [CTEST] [LINK libs...] [DEFS defs...])
# Builds into bin/. CTEST also registers it with ctest. The arch flags are applied at the end of the
# file, because these executables recompile Deepity's header-only kernels and would otherwise
# fall back to the compiler's default ISA.
function(deepity_add_test name source)
    cmake_parse_arguments(ARG "CTEST" "" "LINK;DEFS" ${ARGN})
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE Deepity ${ARG_LINK})
    if(ARG_DEFS)
        target_compile_definitions(${name} PRIVATE ${ARG_DEFS})
    endif()
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    if(ARG_CTEST)
        add_test(NAME ${name} COMMAND ${name})
    endif()
    set_property(GLOBAL APPEND PROPERTY DEEPITY_TEST_TARGETS ${name})
endfunction()

if(DEEPITY_BUILD_TESTS)
    # Google Benchmark executables have no pass/fail, so none of them is registered with ctest.
    if(DEEPITY_BUILD_BENCHMARKS)
        deepity_add_test(ActivationBenchmark tests/tActivations.cpp LINK benchmark::benchmark)
        deepity_add_test(GflopsBenchmark tests/tGflopsBenchmark.cpp LINK benchmark::benchmark)
        deepity_add_test(ReadmeBenchmark tests/tReadme.cpp LINK benchmark::benchmark)
    endif()
    deepity_add_test(PCNBenchmark tests/tBenchmark.cpp)

    # Deleted checks are found with `git log --diff-filter=D -- tests/`.
    deepity_add_test(ConvDiagnose tests/tConvDiagnose.cpp CTEST)
    deepity_add_test(WeightCenteringVerify tests/tWeightCenteringVerify.cpp CTEST)
    deepity_add_test(GraphModelAllocVerify tests/tGraphModelAllocVerify.cpp CTEST)
    deepity_add_test(GraphModelRegistryVerify tests/tGraphModelRegistryVerify.cpp CTEST)
    deepity_add_test(ModelIOVerify tests/tModelIOVerify.cpp CTEST)
    deepity_add_test(BidirectionalPCVerify tests/tBidirectionalPCVerify.cpp CTEST)
    deepity_add_test(SafeTensorsVerify tests/tSafeTensorsVerify.cpp CTEST
        DEFS DEEPITY_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    deepity_add_test(FormatFuzz tests/tFormatFuzz.cpp CTEST)

    # The file parsers are rebuilt alone with ASan+UBSan, so this stays quick.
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

    # These call CreateBackend(DEVICE_GPU), which throws in a build without CUDA. Tests that cast to
    # the concrete CUDABackend link DeepityCUDA, and its cublas_v2.h needs the toolkit directly.
    if(DEEPITY_CUDA_ENABLED)
        set(DEEPITY_CUDA_DIRECT DeepityCUDA CUDA::cublas CUDA::cudart)
        deepity_add_test(CUDALaunchErrorVerify tests/tCUDALaunchErrorVerify.cpp LINK CUDA::cudart)
        deepity_add_test(CUDAErrorPropagationVerify tests/tCUDAErrorPropagationVerify.cpp CTEST)
        deepity_add_test(CUDAIntRoundtripVerify tests/tCUDAIntRoundtripVerify.cpp)
        deepity_add_test(CUDAIncrementCounterVerify tests/tCUDAIncrementCounterVerify.cpp LINK CUDA::cudart)
        deepity_add_test(CUDAIncrementCounterSyncVerify tests/tCUDAIncrementCounterSyncVerify.cpp LINK CUDA::cudart)
        deepity_add_test(MatMulLargeAsymmetricVerify tests/tMatMulLargeAsymmetricVerify.cpp)
        deepity_add_test(FullPCNetworkTCudaVerify tests/tFullPCNetworkTCudaVerify.cpp)
        deepity_add_test(FullPCNetworkTModelIOCudaVerify tests/tFullPCNetworkTModelIOCudaVerify.cpp)
        deepity_add_test(FullConvPCNetworkModelIOCudaVerify tests/tFullConvPCNetworkModelIOCudaVerify.cpp)
        deepity_add_test(DirectKPBatchedGPUVerify tests/tDirectKPBatchedGPUVerify.cpp)
        deepity_add_test(DirectKPPCNetworkDepthScalingVsBP tests/tDirectKPPCNetworkDepthScalingVsBP.cpp
            LINK ${DEEPITY_CUDA_DIRECT})
        deepity_add_test(CUDARandomizeVerify tests/tCUDARandomizeVerify.cpp)
        deepity_add_test(CUDARandomizeBenchmark tests/tCUDARandomizeBenchmark.cpp LINK ${DEEPITY_CUDA_DIRECT})
        deepity_add_test(CUDABatchedGemmDepthScaling tests/tCUDABatchedGemmDepthScaling.cpp
            LINK ${DEEPITY_CUDA_DIRECT})
    endif()

    deepity_add_test(DiscriminativeNetworkProfile tests/tDiscriminativeNetworkProfile.cpp)
    deepity_add_test(SimpleNetworkProfile tests/tSimpleNetworkProfile.cpp)

    get_property(DEEPITY_TEST_TARGETS GLOBAL PROPERTY DEEPITY_TEST_TARGETS)
    foreach(DEEPITY_TEST_TARGET ${DEEPITY_TEST_TARGETS})
        if(DEEPITY_TARGET_COMPILE_OPTIONS)
            target_compile_options(${DEEPITY_TEST_TARGET} PRIVATE ${DEEPITY_TARGET_COMPILE_OPTIONS})
        endif()
        if(DEEPITY_TARGET_COMPILE_DEFS)
            target_compile_definitions(${DEEPITY_TEST_TARGET} PRIVATE ${DEEPITY_TARGET_COMPILE_DEFS})
        endif()
    endforeach()
endif()
