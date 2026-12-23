# --- Deepity library ------------------------------------------------

set(DEEPITY_SOURCES
    src/layers/FullPCLayer.cpp
    src/layers/FullConvPCLayer.cpp
    src/layers/AttentionScoresLayer.cpp
    src/layers/AttentionOutputLayer.cpp
    src/layers/DiscriminativePCLayer.cpp
    src/layers/ConvPCLayer.cpp
    src/layers/SimpleConvPCLayer.cpp
    src/layers/SimplePCLayer.cpp
    src/layers/GaussSeidelPCLayer.cpp
    src/layers/DirectKPPCLayer.cpp
    src/networks/FullPCNetwork.cpp
    src/networks/FullConvPCNetwork.cpp
    src/networks/DiscriminativePCNetwork.cpp
    src/networks/ConvPCNetwork.cpp
    src/networks/SimplePCNetwork.cpp
    src/networks/GaussSeidelPCNetwork.cpp
    src/networks/SimpleConvPCNetwork.cpp
    src/networks/DirectKPPCNetwork.cpp
    src/utils/StreamAlignedBatcher.cpp
    src/io/SafeTensors.cpp
    src/io/DType.cpp
    src/io/MappedFile.cpp
    src/backend/Backend.cpp
    src/backend/CPUBackend.cpp
    src/backend/CPUBackendT.cpp
    src/backend/Tensor.cpp
    src/layers/FullPCLayerT.cpp
    src/graph/GraphModel.cpp
    src/graph/BuiltinRules.cpp
    src/graph/GraphIO.cpp
    src/layers/SimplePCLayerT.cpp
    src/layers/GaussSeidelPCLayerT.cpp
    src/layers/DirectKPPCLayerT.cpp
    src/layers/SimpleConvPCLayerT.cpp
    src/layers/ConvPCLayerT.cpp
    src/layers/FullConvPCLayerT.cpp
)

# CUDAPluginLoader.cpp is unconditional, not gated on DEEPITY_CUDA_ENABLED:
# it's plain OS dynamic-loading code (dlopen/LoadLibrary), with no CUDA
# headers of its own, so it belongs in Deepity itself rather than the
# DeepityCUDA plugin target below -- it's what finds and loads that
# plugin at runtime, on every build regardless of whether THIS build has
# a CUDA toolkit. See CUDAPluginLoader.h for why: the actual .cu sources
# (and cuBLAS/cudart/cuDNN/CUTLASS) live in the separate DeepityCUDA
# target instead of here, so a CPU-only `import deepity` never has a
# hard link-time dependency on CUDA.
list(APPEND DEEPITY_SOURCES src/backend/CUDAPluginLoader.cpp)

add_library(Deepity ${DEEPITY_SOURCES})

if(DEEPITY_TARGET_COMPILE_OPTIONS)
    target_compile_options(Deepity PRIVATE ${DEEPITY_TARGET_COMPILE_OPTIONS})
endif()
if(DEEPITY_TARGET_COMPILE_DEFS)
    target_compile_definitions(Deepity PRIVATE ${DEEPITY_TARGET_COMPILE_DEFS})
endif()

if(DEEPITY_PGO_COMPILE_FLAGS)
    # COMPILE_LANGUAGE:CXX guard: Deepity's sources are C++/CUDA when
    # DEEPITY_CUDA_ENABLED, and nvcc doesn't understand these GCC/Clang
    # flags at all. Compile options stay PRIVATE (nothing recompiles
    # Deepity's sources by linking it), but the link options are PUBLIC:
    # -fprofile-generate embeds calls to libgcov's runtime in every
    # object file it touches, so any test/benchmark executable that
    # links this archive needs the SAME flag on ITS OWN final link line
    # too, or the driver never knows to add -lgcov and you get
    # "undefined reference to `__gcov_init'" and friends. PUBLIC makes
    # target_link_libraries(... Deepity) propagate that automatically.
    target_compile_options(Deepity PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${DEEPITY_PGO_COMPILE_FLAGS}>
    )
    target_link_options(Deepity PUBLIC ${DEEPITY_PGO_LINK_FLAGS})
endif()

if(DEEPITY_USE_MKL AND DEEPITY_BLAS_RESOLVED)
    target_compile_definitions(Deepity PUBLIC DEEPITY_USE_MKL)
endif()

# cblas_sgemm_batch() is a relatively recent OpenBLAS extension (and not
# verified at all against MKL's own batch-GEMM entry point) -- some
# distros/manylinux images still ship an OpenBLAS without it. Probe for
# the actual declaration rather than assuming it from "not MKL", so
# CPUBackend::MatMulBatched() can fall back to its safe sequential-loop
# default on any BLAS that lacks it, instead of a link/compile error.
if(DEEPITY_BLAS_RESOLVED)
    include(CheckSymbolExists)
    set(CMAKE_REQUIRED_INCLUDES ${BLAS_INCLUDE_DIR})
    check_symbol_exists(cblas_sgemm_batch "cblas.h" DEEPITY_HAVE_CBLAS_SGEMM_BATCH)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(DEEPITY_HAVE_CBLAS_SGEMM_BATCH)
        target_compile_definitions(Deepity PRIVATE DEEPITY_HAVE_CBLAS_SGEMM_BATCH)
    endif()
endif()

target_include_directories(Deepity PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${BLAS_INCLUDE_DIR}
)

target_include_directories(Deepity SYSTEM PUBLIC
    ${sleef_SOURCE_DIR}/include
    ${sleef_BINARY_DIR}/include
)

target_link_libraries(Deepity PUBLIC
    ${BLAS_LIBRARIES}
    OpenMP::OpenMP_CXX
    sleef
)

# hwy is PUBLIC (not PRIVATE like DeepityHighwayKernels below it): the
# quantization templating pass's hwy::float16_t storage type now
# appears in Deepity's own public headers (DTypeTag.h, FullPCLayerT.h),
# so any consumer of Deepity that touches FullPCLayerT<hwy::float16_t, ...>
# -- including this project's own test binaries -- needs hwy/base.h on
# its include path too, not just inside Deepity's own translation units.
target_link_libraries(Deepity PUBLIC hwy)
target_link_libraries(Deepity PRIVATE DeepityHighwayKernels)

# CMAKE_DL_LIBS: dlopen/dlsym/dlerror for CUDAPluginLoader.cpp (empty on
# Windows, where it's windows.h's LoadLibrary/GetProcAddress instead --
# no extra library needed there).
target_link_libraries(Deepity PRIVATE ${CMAKE_DL_LIBS})

# DEEPITY_USE_CUDA stays PUBLIC here even though cuBLAS/cudart/the .cu
# sources themselves have moved to the DeepityCUDA plugin target below --
# this macro still gates the (CUDA-free, backend-polymorphic)
# DeviceMemoryArenaT<T, AccumT> usage throughout the network/layer
# headers, which has nothing to do with linking CUDA directly.
if(DEEPITY_CUDA_ENABLED)
    target_compile_definitions(Deepity PUBLIC DEEPITY_USE_CUDA)
endif()

if(DEEPITY_USE_ONEDNN)
    target_link_libraries(Deepity PRIVATE ${DEEPITY_DNNL_TARGET})
    target_compile_definitions(Deepity PUBLIC DEEPITY_USE_ONEDNN)
endif()

target_compile_definitions(Deepity PUBLIC SLEEF_STATIC_LIBS)
