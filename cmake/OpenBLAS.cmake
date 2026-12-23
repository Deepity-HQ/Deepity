# --- OpenBLAS -------------------------------------------------------

if(WIN32)
    set(OPENBLAS_WIN_URL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.34/OpenBLAS-0.3.34-x64.zip"
        CACHE STRING "URL of the official OpenBLAS prebuilt Windows release zip")

    FetchContent_Declare(
        openblas_prebuilt
        URL ${OPENBLAS_WIN_URL}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(openblas_prebuilt)

    set(BLAS_INCLUDE_DIR "${openblas_prebuilt_SOURCE_DIR}/include")

    find_library(OPENBLAS_IMPLIB
        NAMES openblas libopenblas
        PATHS "${openblas_prebuilt_SOURCE_DIR}/lib"
        REQUIRED
    )
    find_file(OPENBLAS_DLL
        NAMES libopenblas.dll openblas.dll
        PATHS "${openblas_prebuilt_SOURCE_DIR}/bin"
        REQUIRED
    )
    message(STATUS "OPENBLAS_DLL resolved to: ${OPENBLAS_DLL}")

    add_library(openblas_dll SHARED IMPORTED)
    set_target_properties(openblas_dll PROPERTIES
        IMPORTED_LOCATION "${OPENBLAS_DLL}"
        IMPORTED_IMPLIB "${OPENBLAS_IMPLIB}"
    )
    set(BLAS_LIBRARIES openblas_dll)
else()
    set(DEEPITY_BLAS_RESOLVED FALSE)

    if(DEEPITY_USE_MKL)
        find_package(MKL CONFIG QUIET)
        if(MKL_FOUND)
            message(STATUS "Using Intel MKL (found via MKLConfig.cmake).")
            set(BLAS_LIBRARIES MKL::MKL)
            get_target_property(BLAS_INCLUDE_DIR MKL::MKL INTERFACE_INCLUDE_DIRECTORIES)
            set(DEEPITY_BLAS_RESOLVED TRUE)

            if(UNIX AND NOT APPLE)
                # MKL's default threading layer links against Intel's OWN
                # OpenMP runtime (libiomp5), a SEPARATE oneAPI component
                # (.../compiler/<ver>/lib) from MKL itself
                # (.../mkl/<ver>/lib) -- pulled in via MKL's own link
                # flags rather than an IMPORTED_LOCATION-bearing CMake
                # target, so CMake's automatic build-tree RPATH
                # propagation (the mechanism that already puts MKL's own
                # lib dir on every linked binary's RPATH for free, no
                # code needed) never sees it. Without this, EVERY binary
                # linking MKL -- deepity_ext and every C++ test executable
                # alike -- fails at load time ("libiomp5.so: cannot open
                # shared object file") unless LD_LIBRARY_PATH happens to
                # be set by hand. Same class of gap DEEPITY_OMP_DLL above
                # already works around for Windows' OpenMP DLL.
                if(NOT DEEPITY_IOMP5_LIB)
                    get_filename_component(_mkl_cmake_dir "${MKL_DIR}" DIRECTORY)
                    get_filename_component(_mkl_lib_dir "${_mkl_cmake_dir}" DIRECTORY)
                    get_filename_component(_mkl_ver_dir "${_mkl_lib_dir}" DIRECTORY)
                    get_filename_component(_mkl_root_dir "${_mkl_ver_dir}" DIRECTORY)
                    get_filename_component(_oneapi_root "${_mkl_root_dir}" DIRECTORY)

                    file(GLOB _oneapi_compiler_lib_dirs "${_oneapi_root}/compiler/*/lib")
                    find_library(DEEPITY_IOMP5_LIB
                        NAMES iomp5
                        PATHS "${_oneapi_root}/compiler/latest/lib" ${_oneapi_compiler_lib_dirs}
                        NO_DEFAULT_PATH
                    )
                    if(NOT DEEPITY_IOMP5_LIB)
                        # Normal system search, covers a non-oneAPI MKL
                        # install (e.g. a distro package) where libiomp5
                        # might already be on the default linker path.
                        find_library(DEEPITY_IOMP5_LIB NAMES iomp5)
                    endif()
                endif()

                if(DEEPITY_IOMP5_LIB)
                    get_filename_component(DEEPITY_IOMP5_LIB_DIR "${DEEPITY_IOMP5_LIB}" DIRECTORY)
                    message(STATUS "Intel OpenMP runtime (libiomp5) resolved to: ${DEEPITY_IOMP5_LIB}")
                    # CMake's own intended global knob for exactly this --
                    # unlike the per-target compile-flag scoping used
                    # elsewhere in this file for ISA portability, RPATH
                    # has no "defeats runtime SIMD dispatch" concern, so a
                    # directory-wide default here is the right tool, not
                    # a repeat of that earlier anti-pattern.
                    list(APPEND CMAKE_BUILD_RPATH "${DEEPITY_IOMP5_LIB_DIR}")
                    list(APPEND CMAKE_INSTALL_RPATH "${DEEPITY_IOMP5_LIB_DIR}")
                else()
                    message(WARNING "DEEPITY_USE_MKL is ON, but Intel's OpenMP runtime "
                        "(libiomp5) could not be located automatically. Built "
                        "binaries (including deepity_ext) will fail to load at "
                        "runtime unless libiomp5's directory is on the loader's "
                        "search path (e.g. LD_LIBRARY_PATH), or reconfigure with "
                        "-DDEEPITY_IOMP5_LIB=<path/to/libiomp5.so>.")
                endif()
            endif()
        else()
            message(WARNING "DEEPITY_USE_MKL was set, but MKL was not found "
                "(is oneAPI/MKL installed and sourced? e.g. "
                "'source /opt/intel/oneapi/setvars.sh'). "
                "Falling back to OpenBLAS.")
        endif()
    endif()

    if(NOT DEEPITY_BLAS_RESOLVED)
        set(BLA_VENDOR OpenBLAS)
        find_package(BLAS REQUIRED)

        if(UNIX AND NOT APPLE)
            # Some distros (Fedora/RHEL) package OpenBLAS as separate
            # serial/pthread/openmp builds behind one generic
            # "libopenblas.so" alternative, which find_package(BLAS)
            # above resolves blindly to whatever that alternative
            # currently points to. On this project's own dev machine
            # that silently resolved to the SERIAL build: every GEMM
            # call -- the majority of a train step's wall-clock time --
            # ran on a single core while this engine's own OpenMP
            # elementwise kernels used several (confirmed via
            # openblas_get_num_threads() returning 1 regardless of what
            # was requested). Prefer an explicitly-named threaded
            # variant over whatever the generic alternative happens to
            # point to. OpenMP-threaded, not pthread, to match this
            # project's own threading model instead of running two
            # separate thread pools against each other.
            find_library(DEEPITY_OPENBLAS_THREADED_LIB NAMES openblaso)
            if(DEEPITY_OPENBLAS_THREADED_LIB)
                message(STATUS "Using explicitly multi-threaded OpenBLAS: "
                    "${DEEPITY_OPENBLAS_THREADED_LIB} (overriding find_package(BLAS)'s "
                    "generic result: ${BLAS_LIBRARIES})")
                set(BLAS_LIBRARIES "${DEEPITY_OPENBLAS_THREADED_LIB}")
            else()
                message(WARNING "Could not find an explicitly multi-threaded OpenBLAS "
                    "variant (e.g. libopenblaso.so); falling back to find_package(BLAS)'s "
                    "generic result: ${BLAS_LIBRARIES}. If that resolves to a SERIAL "
                    "OpenBLAS build, every GEMM call runs on a single CPU core -- verify "
                    "with openblas_get_num_threads() if train steps seem slow.")
            endif()
        endif()

        find_path(BLAS_INCLUDE_DIR
            NAMES cblas.h
            PATH_SUFFIXES openblas include/openblas
            REQUIRED
        )
    endif()
endif()
