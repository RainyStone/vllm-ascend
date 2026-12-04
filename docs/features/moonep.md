# MoonEP on vLLM Ascend main

## Current build

MoonEP is available on Ascend950 (A5). The vLLM Ascend build includes the
MoonEP CANN operators, native extension and pinned SHMEM runtime. The
integration uses the bundled `vllm_ascend.moonep` package.

## Execution integration

- `AscendRoutedExperts` registers the actual owner of expert Parameters.
  Runtime allocation and weight publication occur after model weight loading
  in Model Runner V2, before the first forward.
- With `enable_moonep` enabled, MoE steps use `MoonEPCommImpl`
  (`MoECommType.MOONEP_SHMEM`). With MoonEP disabled, the hardware policy
  selects the native backend.
- MoonEP selects a common capacity across EP ranks and dispatches the actual
  token count through the SDK. Weighted combine uses the source rank's FP32
  Top-K weights and Home/Slot group counts to process valid rows.
- `moonep_weight_manager.py` publishes local expert tensors to SHMEM Home,
  manages shared prefetch Slots, and builds zero-copy Home/Slot MLP views.
  Supported BF16 and W4A8MXFP parameters can use Home as backing storage after
  publication. V2 accounts for the net change in live Torch allocations after
  MoonEP initialization when budgeting the KV cache.
- `SlotMLPLayerView` supplies Home/Slot aliases to native quant-method hooks.
  Replacing only `MoEMlpComputeInput.weights` is insufficient in v0.30 because
  the hooks obtain tensors from `layer`. The view supplies weights and scales
  without swapping live model Parameters on each forward.
- BF16 and W4A8MXFP/MXFP8 use SDK dispatch and fused publication. The
  dispatcher's row counts determine the valid portion of the output shard.
- Layer selection at the MoE call identifies which weights to prefetch.
  When enabled, the side stream starts prefetch after planning. The main stream
  waits before the unified MLP, or between Home GEMM1 and Slot GEMM1 in Home
  overlap mode. Home overlap requires the optional expert cache to be disabled.

MoonEP requires expert parallelism over multiple ranks, contiguous linear
expert placement, eager execution, and supported unsplit expert tensors.
Dynamic EPLB, mix placement, expert bias, split expert lists, and MoE LoRA are
rejected. Home GEMM supports BF16 gated activations from the existing path and
W4A8MXFP with SiLU; other Home backends fail explicitly.
Native Off retains its own EPLB and communication paths.

## MoonEP semantic compatibility

Non-MoonEP execution follows the main baseline. MoonEP reuses its quant-method
GMM and activation-quantization hooks through a read-only Home/Slot weight view;
the public MLP implementation and native quantization methods are unchanged.

Both ordinary Slot and BF16 Home execution honor the configured SwiGLUStep
limit. A missing or zero limit retains the MoonEP default of 7.0. Quantized Home
supports W4A8MXFP with SiLU only and rejects other activations before device work.
The old quantized Home path accepted some non-SiLU configurations while executing
SiLU; that unchecked behavior is not restored.

On Ascend950, MTE and UDMA dispatch MXFP8 activation rows and group32 scales
into separate contiguous planes in the symmetric receive window. GMM1 reads both
in place. After that read completes, BF16 and W4A8MXFP GMM2 write the expert
outputs directly into the same window on the model stream. Weighted Combine
synchronizes ranks before reading those BF16 rows.
In UDMA mode, token workers send the activation rows over UDMA; the remaining
vector cores transfer the small scale rows with MTE before duplicate expansion.
With source deduplication, the receiving rank expands the primary row in both
planes. BF16 uses a single contiguous activation plane. Standalone Buffer
callers can opt into the shared window with `dispatch_mxfp8(..., zero_copy=True)`.

MXFP8 selection recognizes both the torch-npu E8M0 format identifier emitted by
v0.30 quantization methods and the native torch E8M0 tensor dtype. An unspecified
scale format retains the implicit-E8M0 convention. A byte-carrier dtype alone
does not declare E8M0 semantics. The selector still checks original contiguous
BF16 input, E4M3 activation metadata, E8M0 runtime support and SDK wire geometry;
unsupported formats, missing ABI symbols and execution errors do not retry BF16.

Stage events are recorded only when the routed layer returns shared-expert
milestones and shared-expert multistream overlap is enabled. The GMM2 event is
recorded after activation/quantization and before GMM2. Dispatch and combine
events keep their existing stage boundaries. This optimization does not remove
prefetch-ready waits, SHMEM barriers or dedicated UDMA QP dependencies.

## Configuration

Enable the integration with:

```text
--enable-expert-parallel --enforce-eager
--additional-config '{"enable_moonep": true}'
```

MoonEP allocates one set of symmetric communication buffers for the largest
capacity in each expert geometry. Smaller capacities use prefix views of these
buffers and retain their own planning grid, route indices and cached outputs.
Ranks select the smallest configured capacity that fits the shared step token
count. When that count is unavailable, all ranks use the largest capacity.

The engine switch defaults to false. MoonEP also reads these environment
parameters:

| Parameter | Default / meaning |
| --- | --- |
| MOONEP_TRANSPORT_TYPE | mte; mte or udma |
| MOONEP_SHMEM_BOOTSTRAP_TYPE | ipport; ipport or uid |
| MOONEP_SHMEM_BOOTSTRAP_PORT | 28765 |
| MOONEP_REDUNDANT_EXPERT_SLOT_COUNT | unset; resolved from local expert count |
| MOONEP_CACHED_REDUNDANT_EXPERT_COUNT | 0; persistent remote-expert cache disabled |
| MOONEP_PREFETCH_SIDE_STREAM_OVERLAP | dispatch; none, dispatch, dispatch\|home_gemm1 |
| MOONEP_POOL_TOKEN_CAPACITY_TIERS | unset; automatic capacity ladder |
| MOONEP_POOL_MAX_TIER_COUNT | 32 |
| MOONEP_POOL_MEMORY_BUDGET_MB | 2048 MiB per-shape estimate, not a global VRAM limit |

MoonEP planning settings are documented with the native operators in `csrc/moonep/README.md`.
Collective settings must agree across EP ranks.
UDMA overlap retains the dedicated-QP requirement. The existing SDK runtime
rejects expandable NPU allocator segments; keep
`PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` for MoonEP.

## SHMEM compatibility with memfabric

SHMEM's device-state getter must have local symbol binding when memfabric is
loaded in the same worker. Both libraries otherwise export the legacy
`HybmGetInitDeviceId()` name, allowing SHMEM to read memfabric's uninitialized
device number and fail initialization. The integrated build applies the SHMEM
internal visibility patch when building the bundled SHMEM runtime.

## Validation handoff

For changes to dispatch or combine, validate BF16 and MXFP8 on multiple ranks
with empty and uneven batches, changing capacities, and optional shared experts.
For changes to weight management, also check the prefetch and cache event order.
Use matched Off/On configurations for performance comparisons and record the
exact revisions and settings with the results.
