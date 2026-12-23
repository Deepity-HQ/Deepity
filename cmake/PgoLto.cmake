# --- Profile-Guided Optimization (PGO) --------------------------------
# Two-pass workflow driven by build.py, not something to invoke directly:
# GENERATE builds an instrumented binary, a representative workload runs
# against it to collect real branch/call-frequency data, then USE
# rebuilds using that data. GCC/Clang only -- MSVC's PGO mechanism
# (/GENPROFILE, a Visual-Studio-integrated flow) is different enough that
# a single unified code path here isn't practical; MSVC falls back to a
# plain, un-instrumented build with a warning instead of silently doing
# something unexpected.
#
# Applied ONLY to Deepity/deepity_ext (via target_compile_options/
# target_link_options below, once those targets exist), NOT globally:
# the pgo_workload.py profiling run only ever exercises our own code, so
# third-party FetchContent deps (Google Benchmark, nanobind-static,
# sleef, ...) would compile with instrumentation but never actually
# execute during the workload, then fail the USE pass outright wherever
# a dependency's own CMakeLists.txt treats -Wmissing-profile as an error
# (Google Benchmark does). Restricting PGO to the two targets that are
# actually profiled avoids that entirely, and is also just the correct
# scope: nothing else here is what PGO is meant to optimize.
set(DEEPITY_PGO_MODE "OFF" CACHE STRING "PGO mode: OFF, GENERATE, or USE")
set_property(CACHE DEEPITY_PGO_MODE PROPERTY STRINGS OFF GENERATE USE)
set(DEEPITY_PGO_DATA_DIR "${CMAKE_BINARY_DIR}/pgo-data" CACHE PATH "Directory for PGO profile data (shared by both GENERATE and USE passes)")

set(DEEPITY_PGO_COMPILE_FLAGS "")
set(DEEPITY_PGO_LINK_FLAGS "")

if(NOT DEEPITY_PGO_MODE STREQUAL "OFF")
    if(MSVC)
        message(WARNING "DEEPITY_PGO_MODE=${DEEPITY_PGO_MODE} was requested, but "
            "this codebase's PGO support targets GCC/Clang only -- MSVC's PGO "
            "workflow differs significantly and isn't implemented here. "
            "Building without PGO instrumentation.")
    elseif(DEEPITY_PGO_MODE STREQUAL "GENERATE")
        list(APPEND DEEPITY_PGO_COMPILE_FLAGS -fprofile-generate=${DEEPITY_PGO_DATA_DIR})
        list(APPEND DEEPITY_PGO_LINK_FLAGS -fprofile-generate=${DEEPITY_PGO_DATA_DIR})
        message(STATUS "PGO: instrumented (GENERATE) build -- profile data will be written to ${DEEPITY_PGO_DATA_DIR}")
    elseif(DEEPITY_PGO_MODE STREQUAL "USE")
        list(APPEND DEEPITY_PGO_COMPILE_FLAGS -fprofile-use=${DEEPITY_PGO_DATA_DIR})
        list(APPEND DEEPITY_PGO_LINK_FLAGS -fprofile-use=${DEEPITY_PGO_DATA_DIR})
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
            # GCC-specific: tolerates minor profile/source mismatches
            # gracefully instead of hard-failing. Clang doesn't need or
            # recognize this flag.
            list(APPEND DEEPITY_PGO_COMPILE_FLAGS -fprofile-correction)
        endif()
        message(STATUS "PGO: optimized (USE) build -- reading profile data from ${DEEPITY_PGO_DATA_DIR}")
    endif()
endif()

# --- Link-Time Optimization (LTO/IPO) --------------------------------
# Uses CMake's portable INTERPROCEDURAL_OPTIMIZATION property rather than
# a raw -flto flag: this correctly maps to -flto on GCC/Clang and
# /GL+/LTCG on MSVC, and check_ipo_supported() lets this degrade
# gracefully (a warning, not a hard build failure) on toolchains that
# don't support it at all. Applied to Release builds only -- LTO
# meaningfully slows compilation with no benefit for Debug builds.
include(CheckIPOSupported)
check_ipo_supported(RESULT DEEPITY_IPO_SUPPORTED OUTPUT DEEPITY_IPO_ERROR)

# check_ipo_supported() only confirms the COMPILER can emit LTO objects --
# it says nothing about whether the LINKER driving the final executable
# can read them. Clang emits LLVM bitcode, which GNU ld (bfd), the
# default system linker on most Linux distros, cannot read at all
# ("file format not recognized") -- only lld (or gold+LLVMgold.so) can.
# GCC's own bitcode format has the same bfd-plugin requirement but bfd
# distros normally ship GCC's LTO plugin by default, which is why this
# only bites Clang. Without this check, a machine where Clang happens to
# be the detected compiler links every executable target successfully
# right up until this exact failure, with no earlier signal.
set(DEEPITY_IPO_DISABLED_BY_LINKER_CHECK FALSE)
if(DEEPITY_IPO_SUPPORTED AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
    find_program(DEEPITY_LLD_PROGRAM NAMES ld.lld lld)
    if(DEEPITY_LLD_PROGRAM)
        message(STATUS "Clang + LTO detected: using lld (${DEEPITY_LLD_PROGRAM}) as the "
            "linker, since the default system linker can't read Clang's LTO bitcode.")
        add_link_options(-fuse-ld=lld)
    else()
        set(DEEPITY_IPO_SUPPORTED FALSE)
        set(DEEPITY_IPO_DISABLED_BY_LINKER_CHECK TRUE)
        message(WARNING "Clang was detected as the compiler, but lld (the only linker "
            "that can read Clang's LTO bitcode objects on this platform) was not found. "
            "Disabling LTO for this build -- otherwise every executable target would "
            "fail to link with \"file format not recognized\". Install lld (e.g. "
            "'dnf install lld') and reconfigure to get LTO working with Clang.")
    endif()
endif()

if(NOT DEEPITY_IPO_SUPPORTED AND NOT DEEPITY_IPO_DISABLED_BY_LINKER_CHECK)
    message(WARNING "LTO/IPO not supported by this toolchain: ${DEEPITY_IPO_ERROR}. Building without it.")
endif()

message(STATUS "CXX compiler: ${CMAKE_CXX_COMPILER}")
