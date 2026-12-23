# --- DeepityCUDA: the actual CUDA backend, as a separate plugin -------
#
# Deliberately its own SHARED library, not part of Deepity: this is
# where cuBLAS/cudart/cuDNN/CUTLASS and the .cu kernel sources actually
# live, so none of that is a link-time dependency of the main Deepity
# library/deepity_ext extension module. CUDAPluginLoader.cpp (compiled
# into Deepity instead) dlopen()s/LoadLibrary()s this at runtime, only
# when DeviceType::DEVICE_GPU is actually requested -- see its header
# for the full reasoning. Lands in the same output directory as Deepity
# (CMAKE_RUNTIME_OUTPUT_DIRECTORY, set at the top of this file) for
# build-tree executables, and is installed alongside deepity_ext below
# for the wheel.
if(DEEPITY_CUDA_ENABLED)
    FetchContent_Declare(
        cutlass
        GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
        # v3.7.0, not a newer 4.x: this project only targets compute_70
        # through compute_90 (Volta-Hopper), has no use for Blackwell
        # (SM100/SM103) kernels, and 4.8.0's SM100/SM103 headers hit a
        # real, currently-unfixed MSVC bug (constexpr functions can't
        # return dim3, a nonliteral type) that GCC doesn't reject --
        # confirmed via CUTLASS's own v3.8.0 (first Blackwell) release
        # notes: "CUTLASS 3.x builds are known to be down on Windows
        # platforms for all CUDA toolkits." v3.7.0 is the last tag before
        # Blackwell support was added, so the broken files don't exist.
        GIT_TAG v3.7.0
    )
    set(CUTLASS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(CUTLASS_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(CUTLASS_ENABLE_TOOLS OFF CACHE BOOL "" FORCE)
    set(CUTLASS_ENABLE_LIBRARY OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cutlass)

    add_library(DeepityCUDA SHARED
        src/backend/cuda/CUDABackendCore.cu
        src/backend/cuda/CUDABackendGemm.cu
        src/backend/cuda/CUDABackendElementwise.cu
        src/backend/cuda/CUDABackendActivations.cu
        src/backend/cuda/CUDABackendFusedOps.cu
        src/backend/cuda/CUDABackendOptimizer.cu
        src/backend/cuda/CUDABackendConv.cu
        src/backend/cuda/CUDABackendCudnnConv.cu
        src/backend/cuda/CUDAPluginExports.cpp
    )

    target_include_directories(DeepityCUDA PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${BLAS_INCLUDE_DIR}
    )
    target_compile_definitions(DeepityCUDA PRIVATE DEEPITY_USE_CUDA)
    target_compile_options(DeepityCUDA PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

    # Same arch flags/defs Deepity's own sources get. On Linux this is
    # GCC-style (-march=...), which nvcc forwards to g++ without issue --
    # but on MSVC it's /arch:AVX2, which nvcc misparses as a stray input
    # file the same way it misparsed /openmp:llvm above. CXX-only here
    # for the same reason documented there (an -Xcompiler="..." wrap was
    # tried and discarded: MSBuild's own command-line serialization
    # corrupted it for some, not all, .cu files). The .cu files' actual
    # compute work happens in CUDA kernels, not host-side AVX2
    # intrinsics, so skipping this for CUDA language costs nothing real.
    if(DEEPITY_TARGET_COMPILE_OPTIONS)
        if(MSVC)
            target_compile_options(DeepityCUDA PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${DEEPITY_TARGET_COMPILE_OPTIONS}>)
        else()
            target_compile_options(DeepityCUDA PRIVATE ${DEEPITY_TARGET_COMPILE_OPTIONS})
        endif()
    endif()
    if(DEEPITY_TARGET_COMPILE_DEFS)
        target_compile_definitions(DeepityCUDA PRIVATE ${DEEPITY_TARGET_COMPILE_DEFS})
    endif()

    # PRIVATE Deepity: DeepityCUDA calls back into Deepity's own compiled
    # utility code (Tensor, shared backend helpers), but nothing in
    # Deepity ever names a DeepityCUDA symbol directly -- the dependency
    # only goes this one direction.
    target_link_libraries(DeepityCUDA PRIVATE Deepity CUDA::cublas CUDA::cudart CUTLASS)

    if(DEEPITY_CUDNN_ENABLED)
        target_include_directories(DeepityCUDA PRIVATE ${DEEPITY_CUDNN_INCLUDE_DIR})
        target_link_libraries(DeepityCUDA PRIVATE ${DEEPITY_CUDNN_LIBRARY})
        target_compile_definitions(DeepityCUDA PRIVATE DEEPITY_USE_CUDNN)
    endif()
endif()
