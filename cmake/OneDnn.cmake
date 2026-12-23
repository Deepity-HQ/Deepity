if(DEEPITY_USE_ONEDNN)
    set(DEEPITY_DNNL_RESOLVED FALSE)

    if(DEEPITY_ONEDNN_SYSTEM)
        find_package(dnnl CONFIG QUIET)
        if(TARGET DNNL::dnnl)
            message(STATUS "Using system oneDNN (found via find_package(dnnl)).")
            set(DEEPITY_DNNL_TARGET DNNL::dnnl)
            set(DEEPITY_DNNL_RESOLVED TRUE)
        else()
            message(WARNING "DEEPITY_ONEDNN_SYSTEM is ON, but no system oneDNN "
                "install was found (e.g. 'dnf install onednn-devel' on Fedora/RHEL). "
                "Falling back to building oneDNN from source.")
        endif()
    endif()

    if(NOT DEEPITY_DNNL_RESOLVED)
        # Only the forward matmul primitive is needed -- Deepity computes
        # its own backward/feedback pass manually, never via a oneDNN
        # primitive -- so both the primitive set and the workload
        # (training-specific primitives need backward variants too) are
        # restricted to keep the build small.
        set(DNNL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(DNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(DNNL_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
        set(DNNL_ENABLE_WORKLOAD "INFERENCE" CACHE STRING "" FORCE)
        set(DNNL_ENABLE_PRIMITIVE "MATMUL" CACHE STRING "" FORCE)
        # Graph API (whole-subgraph pattern fusion) can't coexist with
        # restricting ONEDNN_ENABLE_PRIMITIVE -- not needed here, we're
        # only calling the matmul primitive directly.
        set(ONEDNN_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
        set(DNNL_GPU_RUNTIME "NONE" CACHE STRING "" FORCE)
        # Shares Intel's iomp5 runtime with MKL rather than standing up a
        # third thread pool alongside OpenBLAS's own (see this session's
        # earlier, ultimately-false lead chasing oversubscription via perf).
        set(DNNL_CPU_RUNTIME "OMP" CACHE STRING "" FORCE)

        FetchContent_Declare(
            onednn
            GIT_REPOSITORY https://github.com/oneapi-src/oneDNN.git
            GIT_TAG v3.13.4
        )
        FetchContent_MakeAvailable(onednn)
        set(DEEPITY_DNNL_TARGET dnnl)

        # Silence warnings from oneDNN's own source -- it's a vendored
        # dependency we don't maintain, its warnings aren't actionable
        # here, and they'd otherwise show up next to this project's own
        # in every build log. oneDNN's own CMakeLists.txt spreads its
        # library across several targets (dnnl, dnnl_common, dnnl_cpu,
        # dnnl_cpu_x64, ...) defined in nested subdirectories, so this
        # walks every directory FetchContent pulled in rather than
        # naming targets by hand -- new oneDNN versions can rename or
        # add targets without silently losing this suppression.
        function(deepity_silence_warnings_recursive dir)
            get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
            foreach(target ${targets})
                if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
                    target_compile_options(${target} PRIVATE -w)
                elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
                    target_compile_options(${target} PRIVATE /w)
                endif()
            endforeach()
            get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
            foreach(subdir ${subdirs})
                deepity_silence_warnings_recursive("${subdir}")
            endforeach()
        endfunction()
        deepity_silence_warnings_recursive("${onednn_SOURCE_DIR}")
    endif()
endif()
