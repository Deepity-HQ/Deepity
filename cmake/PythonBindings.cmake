# --- deepity (Python bindings) ---------------------------------------
# Target named `deepity_ext`, not `deepity` -- would collide case-
# insensitively with the `Deepity` library target on Windows/macOS.
# OUTPUT_NAME below still makes the produced file deepity.cpython-*.so.

if(DEEPITY_BUILD_PYTHON_BINDINGS AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    nanobind_add_module(deepity_ext
        bindings/pybinding.cpp
        bindings/AttentionBindings.cpp
        bindings/GraphBindings.cpp
        bindings/GraphExtension.cpp
        bindings/LayerBindings.cpp
        bindings/NetworkBindings.cpp
        bindings/QuantFormatBindings.cpp
        bindings/UtilityBindings.cpp
    )

    target_link_libraries(deepity_ext PRIVATE Deepity)

    if(DEEPITY_TARGET_COMPILE_OPTIONS)
        target_compile_options(deepity_ext PRIVATE ${DEEPITY_TARGET_COMPILE_OPTIONS})
    endif()
    if(DEEPITY_TARGET_COMPILE_DEFS)
        target_compile_definitions(deepity_ext PRIVATE ${DEEPITY_TARGET_COMPILE_DEFS})
    endif()

    if(DEEPITY_PGO_COMPILE_FLAGS)
        # Bindings are pure C++, no COMPILE_LANGUAGE guard needed here.
        target_compile_options(deepity_ext PRIVATE ${DEEPITY_PGO_COMPILE_FLAGS})
        target_link_options(deepity_ext PRIVATE ${DEEPITY_PGO_LINK_FLAGS})
    endif()

    set_target_properties(deepity_ext PROPERTIES
        INTERPROCEDURAL_OPTIMIZATION_RELEASE ${DEEPITY_IPO_SUPPORTED}
    )

    if(WIN32)
        target_compile_definitions(deepity_ext PRIVATE NOMINMAX)
    endif()

    set_target_properties(deepity_ext PROPERTIES
        PREFIX ""
        OUTPUT_NAME "deepity"
    )

    # MODULE targets ignore ARCHIVE_OUTPUT_NAME -- MSVC still names the
    # import lib after OUTPUT_NAME, colliding with Deepity.lib (LNK1149).
    if(MSVC)
        target_link_options(deepity_ext PRIVATE
            "/IMPLIB:$<TARGET_FILE_DIR:deepity_ext>/deepity_ext.lib")
    endif()

    # Modern cross-platform way to copy the compiled extension and required runtime libs
    add_custom_command(TARGET deepity_ext POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:deepity_ext>
        ${CMAKE_SOURCE_DIR}/deepity/
    )
    if(DEEPITY_CUDA_ENABLED)
        # $<TARGET_RUNTIME_DLLS:deepity_ext> below only follows real
        # link-time dependencies, so it never picks up DeepityCUDA (it's
        # dlopen()'d, not linked) -- copy it for local/editable installs
        # the same way deepity_ext itself is copied, just above.
        add_custom_command(TARGET deepity_ext POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:DeepityCUDA>
            ${CMAKE_SOURCE_DIR}/deepity/
        )
    endif()
    add_custom_command(TARGET deepity_ext POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E $<IF:$<BOOL:$<TARGET_RUNTIME_DLLS:deepity_ext>>,copy_if_different,true>
        $<TARGET_RUNTIME_DLLS:deepity_ext>
        ${CMAKE_SOURCE_DIR}/deepity/
        COMMAND_EXPAND_LISTS
    )
    if(DEEPITY_OMP_DLL)
        add_custom_command(TARGET deepity_ext POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${DEEPITY_OMP_DLL}"
            ${CMAKE_SOURCE_DIR}/deepity/
        )
    endif()

    # COMPONENT python_runtime -- pyproject.toml's install.components limits
    # the wheel to this component, since FetchContent deps (oneDNN, SLEEF,
    # benchmark, ...) register their own install() rules with no COMPONENT,
    # and those static libs/headers/docs have no business in a Python wheel.
    install(TARGETS deepity_ext
        COMPONENT python_runtime
        LIBRARY DESTINATION deepity
        RUNTIME DESTINATION deepity
    )

    if(DEEPITY_CUDA_ENABLED)
        # Ships libDeepityCUDA.so/.dll inside the wheel's deepity/ package
        # dir, next to deepity_ext -- CUDAPluginLoader.cpp looks there.
        # Not bundling cuBLAS/cudart themselves: those stay system/
        # pip-installed deps (`pip install pydeepity[cuda]`), excluded
        # from auditwheel/delvewheel repair -- see pyproject.toml.
        install(TARGETS DeepityCUDA
            COMPONENT python_runtime
            LIBRARY DESTINATION deepity
            RUNTIME DESTINATION deepity
        )
    endif()
endif()

if(WIN32)
    install(FILES ${OPENBLAS_DLL} DESTINATION deepity COMPONENT python_runtime)
    if(DEEPITY_OMP_DLL)
        install(FILES ${DEEPITY_OMP_DLL} DESTINATION deepity COMPONENT python_runtime)
    endif()
endif()
