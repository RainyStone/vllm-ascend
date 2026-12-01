# MoonEP in vLLM Ascend

The Python Buffer and SHMEM lifecycle are in `vllm_ascend/moonep`. The native
extension owns SHMEM initialization, symmetric memory and stream submission.
vLLM's fused MoE integration imports this subpackage.

On Ascend950, the native extension calls the MoonEP ACLNN APIs from the
`custom_transformer` CANN operator package. Each operator under
`csrc/moe/moonep_*/` defines its interface and tiling in `op_host/` and its
device entry point in `op_kernel/`. Kernels receive descriptors for the
existing Buffer storage and use the current NPU stream. The Ascend910 native
build uses the existing launcher and shared device implementation.

The normal `build_aclnn.sh` and wheel build include the MoonEP operators
and build the pinned SHMEM submodule. The wheel installs the SHMEM shared
libraries alongside the MoonEP extension. CATLASS is shared with the
other CANN operators in this tree.
