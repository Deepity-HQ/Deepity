# --- DEPENDENCIES ---------------------------------------------------

find_package(OpenMP REQUIRED)

# find_package(OpenMP) only learns the *import* library (via
# OpenMP_omp_LIBRARY, set by build.py on the clang/Ninja Windows path) --
# it has no idea where the runtime DLL lives, so $<TARGET_RUNTIME_DLLS:...>
# further down can't discover or copy it (unlike OPENBLAS_DLL above, which
# is resolved explicitly). Locate it here so it can be bundled the same way.
if(WIN32 AND NOT DEEPITY_OMP_DLL)
    # Don't key off OpenMP_omp_LIBRARY -- it's only populated when
    # cmake_runner.py's CC=clang branch happened to fire. CMake can pick
    # clang as the effective compiler even when that branch never ran
    # (e.g. no MSVC dev shell active, clang just happens to be on PATH),
    # so derive the LLVM install location from CMAKE_CXX_COMPILER itself,
    # which is always correct regardless of how the compiler was chosen.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER)
        get_filename_component(_clang_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_filename_component(_llvm_root "${_clang_bin_dir}" DIRECTORY)
        find_file(DEEPITY_OMP_DLL
            NAMES libomp.dll
            PATHS "${_clang_bin_dir}" "${_llvm_root}/bin" "${_llvm_root}/lib"
            NO_DEFAULT_PATH
        )
    endif()
    if(NOT DEEPITY_OMP_DLL AND OpenMP_omp_LIBRARY)
        # Fall back to the old lookup in case it IS set (e.g. someone
        # invokes cmake directly with -DOpenMP_omp_LIBRARY=...).
        get_filename_component(_omp_lib_dir "${OpenMP_omp_LIBRARY}" DIRECTORY)
        find_file(DEEPITY_OMP_DLL NAMES libomp.dll PATHS "${_omp_lib_dir}" "${_omp_lib_dir}/../bin")
    endif()
    if(NOT DEEPITY_OMP_DLL AND MSVC)
        # MSVC's own OpenMP runtime ships with the VC redistributables --
        # unless /openmp:llvm is in play (see target_compile_options
        # below), in which case MSVC uses LLVM's runtime instead, typically
        # named libomp140.x86_64.dll and shipped inside the VC toolset's
        # own redist tree rather than a standalone LLVM install.
        find_file(DEEPITY_OMP_DLL NAMES vcomp140.dll vcomp140d.dll libomp140.x86_64.dll)
    endif()
    if(DEEPITY_OMP_DLL)
        message(STATUS "DEEPITY_OMP_DLL resolved to: ${DEEPITY_OMP_DLL}")
    else()
        message(WARNING "Could not locate the OpenMP runtime DLL automatically. "
            "You may need to copy it (e.g. libomp.dll from your LLVM install, "
            "or vcomp140.dll for MSVC) next to the build outputs manually, or "
            "reconfigure with -DDEEPITY_OMP_DLL=<path>.")
    endif()
endif()

set(DEEPITY_CUDA_ENABLED OFF)
if(DEEPITY_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # Must be set BEFORE enable_language(CUDA), or nvcc silently falls
        # back to its own old default compute capability -- producing a
        # binary with no kernel image for whatever GPU it's actually run
        # on ("no kernel image is available for execution on the device"
        # at runtime, not a build-time error). Covers V100/T4 (70/75),
        # A100/RTX 30xx (80/86), and H100 (90); override with
        # -DCMAKE_CUDA_ARCHITECTURES=<arch> for a narrower, faster build
        # targeting one known GPU.
        #
        # CUDA 13 dropped Volta support outright -- nvcc 13.x's own
        # compiler rejects "compute_70" as a build-time error ("Unsupported
        # gpu architecture"), not just a runtime "no kernel image" like
        # older too-new/too-old mismatches. Found on OSC: a CUDA 13.2.1
        # module failing exactly this way.
        if(NOT CMAKE_CUDA_ARCHITECTURES)
            if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86;90")
            else()
                set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;90")
            endif()
        endif()
        if(DEEPITY_CCACHE_PROGRAM)
            set(CMAKE_CUDA_COMPILER_LAUNCHER "${DEEPITY_CCACHE_PROGRAM}")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(DEEPITY_CUDA_ENABLED ON)
        message(STATUS "CUDA support enabled.")
    else()
        message(STATUS "CUDA toolkit not found. Building CPU-only.")
    endif()
endif()

# cuDNN ships separately from the CUDA toolkit itself (no CUDAToolkit::
# imported target for it), so it needs its own find_path/find_library --
# checked against an HPC module's own CUDNN_ROOT env var first (Lmod
# modules on clusters like OSC commonly export one, rather than dropping
# cudnn into the CUDA toolkit's own tree), then a -DCUDNN_ROOT=<path>
# override, then the CUDA toolkit's install tree, then standard system
# paths.
set(DEEPITY_CUDNN_ENABLED OFF)
if(DEEPITY_CUDA_ENABLED AND DEEPITY_USE_CUDNN)
    find_path(DEEPITY_CUDNN_INCLUDE_DIR cudnn.h
        HINTS $ENV{CUDNN_ROOT} ${CUDNN_ROOT} ${CUDAToolkit_INCLUDE_DIRS}
        PATH_SUFFIXES include)
    find_library(DEEPITY_CUDNN_LIBRARY cudnn
        HINTS $ENV{CUDNN_ROOT} ${CUDNN_ROOT} ${CUDAToolkit_LIBRARY_DIR}
        PATH_SUFFIXES lib lib64 lib/x64)
    if(DEEPITY_CUDNN_INCLUDE_DIR AND DEEPITY_CUDNN_LIBRARY)
        set(DEEPITY_CUDNN_ENABLED ON)
        message(STATUS "cuDNN found: ${DEEPITY_CUDNN_LIBRARY}")
    else()
        message(WARNING "DEEPITY_USE_CUDNN is ON, but cuDNN was not found "
            "(set -DCUDNN_ROOT=<path> if it's installed somewhere "
            "nonstandard). Falling back to the im2col+GEMM convolution path.")
    endif()
endif()

if(DEEPITY_BUILD_PYTHON_BINDINGS)
    find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)

    # Detect the installed nanobind package and import it into CMake
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)
endif()

include(FetchContent)
