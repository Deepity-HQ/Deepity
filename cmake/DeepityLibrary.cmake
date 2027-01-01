# --- Deepity library ------------------------------------------------

set(DEEPITY_SOURCES
    src/utils/StreamAlignedBatcher.cpp
    src/io/SafeTensors.cpp
    src/io/DType.cpp
    src/io/MappedFile.cpp
    src/backend/Backend.cpp
    src/backend/CPUBackendT.cpp
    src/backend/Tensor.cpp
    src/graph/GraphModel.cpp
    src/graph/BuiltinRules.cpp
    src/graph/GraphIO.cpp
    # Unconditional: plain dlopen/LoadLibrary code with no CUDA headers, so a CPU-only
    # `import deepity` can still find the DeepityCUDA plugin at runtime.
    src/backend/CUDAPluginLoader.cpp
)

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
# quantization templating pass's hwy::float16_t storage type appears
# in Deepity's own public headers, so every consumer needs hwy/base.h
# on its include path too.
target_link_libraries(Deepity PUBLIC hwy)
target_link_libraries(Deepity PRIVATE DeepityHighwayKernels)

# CMAKE_DL_LIBS: dlopen/dlsym/dlerror for CUDAPluginLoader.cpp (empty on
# Windows, where it's windows.h's LoadLibrary/GetProcAddress instead --
# no extra library needed there).
target_link_libraries(Deepity PRIVATE ${CMAKE_DL_LIBS})

# DEEPITY_USE_CUDA stays PUBLIC here even though cuBLAS/cudart/the .cu
# sources themselves have moved to the DeepityCUDA plugin target below --
# this macro still gates the (CUDA-free, backend-polymorphic)
# device-arena usage in the public headers, which has nothing to do
# with linking CUDA directly.
if(DEEPITY_CUDA_ENABLED)
    target_compile_definitions(Deepity PUBLIC DEEPITY_USE_CUDA)
endif()

target_compile_definitions(Deepity PUBLIC SLEEF_STATIC_LIBS)
