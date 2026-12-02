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

MXFP8 always uses fused Dispatch, including packing and unpacking on device.
Omit the legacy `wire_library` argument when calling `Buffer.dispatch_mxfp8()`.

Both MXFP8 Dispatch variants accept source-side deduplication with
`MOONEP_PLANNING_SOURCE_DEDUPLICATION_ENABLED=1`. Start all expert-parallel ranks
with the same setting. Dispatch expands duplicate packets before unpacking,
and weighted Combine applies the original weight to each expert output.

MoE inference publishes the valid expert rows to SHMEM, synchronizes ranks, and
calls weighted Combine. The MTE and UDMA variants both apply local FP32 route
weights before casting the token output to BF16.

Home GMM uses a single operator with device variants for BF16 and W4A8MXFP.
Host tiling selects the variant from the activation dtype. BF16 uses Cube
cores, and W4A8MXFP uses a 1:2 Cube-to-Vector ratio.

The normal `build_aclnn.sh` and wheel build include the MoonEP operators
and build the pinned SHMEM submodule. The wheel installs the SHMEM shared
libraries alongside the MoonEP extension. CATLASS is shared with the
other CANN operators in this tree.
