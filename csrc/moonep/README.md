# MoonEP in vLLM Ascend

The Python Buffer and SHMEM lifecycle are in `vllm_ascend/distributed/moonep`. The runtime in
`csrc/moonep/runtime/` owns SHMEM initialization, symmetric memory and the UDMA queue layout.
vLLM's fused MoE integration imports this subpackage.

MoonEP requires Ascend950 (A5). The public PyTorch extension `vllm_ascend_C` builds the
`*_torch_adpt.cpp` adapters in the five operator directories and calls the MoonEP ACLNN
APIs from the `custom_transformer` CANN operator package. Each operator under
`csrc/moonep/moonep_*/` defines its interface and tiling in `op_host/` and its
device entry point in `op_kernel/`. Build the five device operators through the
vLLM Ascend custom-op package (`csrc/build_aclnn.sh`). The native MoonEP
CMake fragment builds the shared-memory runtime and adds the PyTorch adapters
to the public extension. Kernels run on the current NPU stream using the
existing Buffer storage.

Python submits all five operators through `torch.ops._C_ascend`. BF16 and
MXFP8 use the default and `mxfp8` overloads of `moonep_dispatch`.

BF16 and W4A8MXFP inference supply the local SHMEM shard as the output of the
CANN grouped matmul down projection. Other output tensors use the prefix
publish operation. In both cases, ranks synchronize before weighted Combine.
