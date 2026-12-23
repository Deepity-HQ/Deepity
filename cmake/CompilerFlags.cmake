# --- Compiler flags -------------------------------------------------

if(MSVC)
    # CXX-only: PUBLIC means DeepityCUDA (which links Deepity) would
    # otherwise inherit these too, but nvcc doesn't understand
    # /openmp:llvm directly and misparses it as a stray input file ("A
    # single input file is required..."). A -Xcompiler="..."-wrapped CUDA
    # variant was tried here and actually made things worse: for some
    # (not all) .cu files, MSBuild's own command-line serialization
    # corrupted the string, dropping `-Xcompiler="` and leaving a stray
    # `\"` behind. Not worth chasing a generator-specific escaping bug
    # for what's a host-side optimization/OpenMP nicety, not a
    # correctness requirement -- an unapplied OpenMP pragma is a silent
    # no-op, and CMake's own CUDA Release defaults still optimize .cu
    # files' host-compiled portions regardless.
    target_compile_options(Deepity PUBLIC
        $<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Release>:/O2 /fp:fast /openmp:llvm>>
        $<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:RelWithDebInfo>:/O2 /Zi /fp:fast /openmp:llvm>>
        $<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Debug>:/Od /Zi /W4 /openmp:llvm>>
    )
endif()

target_compile_definitions(Deepity PUBLIC $<$<CONFIG:Debug>:_DEBUG>)

if(WIN32)
    target_compile_definitions(Deepity PUBLIC NOMINMAX)
endif()

set_target_properties(Deepity PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${DEEPITY_IPO_SUPPORTED}
)
