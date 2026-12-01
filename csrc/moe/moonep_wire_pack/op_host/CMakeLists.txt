add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE moonep_wire_pack_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME MoonepWirePack
    OPTIONS --cce-auto-sync=off
        "-I${PROJECT_SOURCE_DIR}/moe/moonep_wire_pack/op_kernel"
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moonep_wire_pack ACLNNTYPE aclnn)
endif()
