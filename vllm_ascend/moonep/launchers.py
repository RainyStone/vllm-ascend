"""
``launch_*`` compatibility shims for the Ascend port.

The moonep stage tests call module-level launchers directly
(``launch_planning``, ``launch_dispatch``, ``launch_combine``,
``launch_inter_rank_sync``) rather than going through ``Buffer``. These shims
keep the ported Ascend tests minimal: they resolve the op object from
``ctx['kernels']`` (created at Buffer init) and call its ``compute``. The former
``launch_dispatch_epilogue`` / ``launch_combine_prologue`` steps are folded into
``launch_dispatch`` / ``launch_combine`` and no longer have their own shims.

One launcher is intentionally *not* shimmed through a Buffer ctx because the
standalone stage tests call it without one:
  - ``launch_prefetch(remote_expert, prefetch_buffers, experts_to_copy, num_sms)``
Its Ascend contract is described in ``ops.py``.
"""

import torch
import torch_npu  # noqa: F401
import os

from ._common import cross_rank_barrier

_PLANNING = None
_DISPATCH = None
_COMBINE = None
_COMBINE_UDMA = None
_PREFETCH_WEIGHT = None


def _env_use_udma(name: str | None = None) -> bool:
    key = 'ASCEND_MOONEP_USE_UDMA' if name is None else f'ASCEND_MOONEP_{name.upper()}_USE_UDMA'
    return os.environ.get(key, '0').strip().lower() in ('1', 'true', 'yes', 'on')


def planning_workspace_sizes(
    num_tokens: int,
    num_topk: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    world_size: int,
    core_num: int,
) -> tuple[int, int]:
    global _PLANNING
    if _PLANNING is None:
        _PLANNING = torch.classes.AscendMoonEP.Planning()
    local_elements = int(
        _PLANNING.local_workspace_elements(
            num_tokens,
            num_topk,
            num_experts,
            world_size,
            core_num,
        )
    )
    symmetric_bytes = int(
        _PLANNING.symmetric_workspace_bytes(
            num_experts,
            num_max_tokens_per_rank,
            world_size,
        )
    )
    return local_elements, symmetric_bytes


def planning_capabilities() -> tuple[bool, bool]:
    """Return native local-count support and the effective source-dedup policy."""
    skips_source_deduplication = getattr(_PLANNING, "skips_source_deduplication", None)
    if skips_source_deduplication is None:
        return False, False
    # This binding was added together with the optional local_counts output.
    return True, bool(skips_source_deduplication())


def launch_planning_op(
    topk_idx: torch.Tensor,
    dst: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    local_workspace: torch.Tensor,
    symmetric_workspace_addr: int,
    symmetric_workspace_bytes: int,
    num_tokens: int,
    num_valid_tokens: int,
    num_topk: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_prefetch_slots: int,
    core_num: int,
    rank: int,
    world_size: int,
    *,
    local_counts: torch.Tensor | None = None,
) -> None:
    global _PLANNING
    if _PLANNING is None:
        _PLANNING = torch.classes.AscendMoonEP.Planning()
    args = (
        topk_idx,
        dst,
        cu_seqlens,
        experts_to_copy,
        dup_groups,
        dup_loffs,
        dup_counts,
        local_workspace,
        symmetric_workspace_addr,
        symmetric_workspace_bytes,
        num_tokens,
        num_valid_tokens,
        num_topk,
        num_experts,
        num_max_tokens_per_rank,
        num_prefetch_slots,
        core_num,
        rank,
        world_size,
        _env_use_udma('planning'),
    )
    if local_counts is None:
        _PLANNING.compute(*args)
    else:
        _PLANNING.compute(*args, local_counts)


def launch_dispatch_op(
    hidden_sh: torch.Tensor,
    route_weights: torch.Tensor | None,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_buf: torch.Tensor,
    route_weights_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor,
    num_tokens: int,
    num_valid_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
) -> None:
    global _DISPATCH
    if _DISPATCH is None:
        _DISPATCH = torch.classes.AscendMoonEP.Dispatch()
    _DISPATCH.compute(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        route_weights_buf,
        sync_buffer,
        num_tokens,
        num_valid_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        _env_use_udma('dispatch'),
    )


def fused_mxfp8_dispatch_available() -> bool:
    global _DISPATCH
    if _DISPATCH is None:
        try:
            _DISPATCH = torch.classes.AscendMoonEP.Dispatch()
        except RuntimeError:
            return False
    return hasattr(_DISPATCH, "compute_mxfp8")


def launch_fused_mxfp8_dispatch(
    ctx, activation, input_scales, output, output_scales, row_bound,
    packed_input, route_weights, plan,
) -> None:
    weights_buf = ctx["weights_buf"].view(torch.float32) if route_weights is not None else None
    _DISPATCH.compute_mxfp8(
        activation, input_scales, output, output_scales, row_bound, packed_input, route_weights,
        plan.dst, plan.dup_groups, plan.dup_loffs, plan.dup_counts,
        ctx["hidden_buf"], weights_buf, ctx["dispatch_sync_buffer"],
        int(ctx["S"]), int(ctx["num_valid_tokens"]), int(ctx["K"]),
        int(ctx["R"]), int(ctx["rank"]), bool(ctx["_dispatch_use_udma"]),
    )


def launch_dispatch_profile_op(
    hidden_sh: torch.Tensor,
    route_weights: torch.Tensor | None,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_buf: torch.Tensor,
    route_weights_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor,
    profile_cycles: torch.Tensor,
    num_tokens: int,
    num_valid_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
) -> None:
    global _DISPATCH
    if _DISPATCH is None:
        _DISPATCH = torch.classes.AscendMoonEP.Dispatch()
    _DISPATCH.compute_profile(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        route_weights_buf,
        sync_buffer,
        profile_cycles,
        num_tokens,
        num_valid_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        _env_use_udma('dispatch'),
    )


def launch_combine_op(
    hidden_buf: torch.Tensor,
    weight_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_sk_out: torch.Tensor,
    route_weights_sk_out: torch.Tensor | None,
    num_tokens: int,
    num_valid_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
) -> None:
    """Select native/UDMA combine from the process environment."""
    global _COMBINE, _COMBINE_UDMA
    if _env_use_udma("combine"):
        if _COMBINE_UDMA is None:
            _COMBINE_UDMA = torch.classes.AscendMoonEP.CombineUrma()
        _COMBINE_UDMA.compute(
            hidden_buf,
            weight_buf,
            sync_buffer,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_sk_out,
            route_weights_sk_out,
            num_tokens,
            num_valid_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
        )
        return

    sk_stride = ((num_topk + 7) // 8) * 8
    route_weights_sk_launch = route_weights_sk_out
    if route_weights_sk_out is not None and sk_stride != num_topk:
        route_weights_sk_launch = torch.empty(
            (num_tokens, sk_stride),
            dtype=torch.float32,
            device=route_weights_sk_out.device,
        )

    if _COMBINE is None:
        _COMBINE = torch.classes.AscendMoonEP.Combine()
    _COMBINE.compute(
        hidden_buf,
        weight_buf,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_sk_out,
        route_weights_sk_launch,
        num_tokens,
        num_valid_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        False,
    )

    if route_weights_sk_out is not None and sk_stride != num_topk:
        route_weights_sk_out.copy_(route_weights_sk_launch[:, :num_topk])


def launch_planning(ctx: dict, topk_flat, tokens_per_expert, cu_seqlens, plan) -> None:
    """Mirror ``moonep.launch_planning``; returns None (the tests assert this)."""
    ctx['kernels']['planning'].compute(
        ctx, topk_flat, tokens_per_expert, cu_seqlens, plan,
        shmem_instance_id=0)
    return None


def launch_dispatch(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    *,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Mirror ``moonep.launch_dispatch``. ``pdl_trigger`` is CUDA-only and ignored."""
    ctx['kernels']['dispatch'].compute(
        ctx, hidden_sh, route_weights_sk, plan,
        build_dedup_map=build_dedup_map, shmem_instance_id=0)
    return None


def launch_dispatch_profile(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    profile_cycles,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Mirror ``moonep.launch_dispatch_profile``. ``pdl_trigger`` is CUDA-only and ignored."""
    ctx['kernels']['dispatch'].compute_profile(
        ctx, hidden_sh, route_weights_sk, plan, profile_cycles,
        build_dedup_map=build_dedup_map, shmem_instance_id=0)
    return None


def launch_combine(
    ctx: dict,
    output_sh,
    plan,
    output_sk=None,
    *,
    pdl_launch: bool = False,
) -> None:
    """Mirror ``moonep.launch_combine`` (Ascend: moonEP_combine kernel)."""
    ctx['kernels']['combine'].compute(
        ctx, output_sh, plan, output_sk=output_sk, shmem_instance_id=0)
    return None


def launch_inter_rank_sync(ctx: dict) -> None:
    """Ascend replacement for the CuTe DSL rank sync kernel: a host-side
    cross-rank signal barrier on the current stream."""
    from ._common import cross_rank_barrier

    cross_rank_barrier(ctx, torch_npu.npu.current_stream().npu_stream)
    return None


def launch_prefetch(
    remote_expert: torch.Tensor,
    prefetch_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    num_sms: int,
) -> torch.Tensor:
    """Prefetch selected expert weights using the registered custom class."""
    assert remote_expert.dtype == torch.bfloat16
    assert remote_expert.ndim == 3
    assert prefetch_buffers.dtype == torch.bfloat16
    assert prefetch_buffers.is_contiguous() and prefetch_buffers.ndim == 3
    assert experts_to_copy.dtype == torch.int32
    assert experts_to_copy.is_contiguous() and experts_to_copy.ndim == 1
    assert remote_expert.device == prefetch_buffers.device
    assert remote_expert.device == experts_to_copy.device
    num_experts = int(remote_expert.shape[0])
    assert prefetch_buffers.shape[0] == experts_to_copy.numel()
    assert remote_expert.shape[1:] == prefetch_buffers.shape[1:]
    assert isinstance(num_sms, int) and num_sms > 0

    global _PREFETCH_WEIGHT
    if _PREFETCH_WEIGHT is None:
        _PREFETCH_WEIGHT = torch.classes.AscendMoonEP.PrefetchWeight(0)
    return _PREFETCH_WEIGHT.compute(
        remote_expert, prefetch_buffers, experts_to_copy,
        num_experts, num_sms, 0, _env_use_udma('prefetch'))



def launch_combine_weighted_op(hidden_buf, source_topk_weights_sk, dst,
        dup_groups, dup_loffs, dup_counts, output_sh,
        num_tokens, num_valid_tokens, hidden_size, num_topk, world_size, rank,
        sync_buffer=None):
    """FP32 weighted reduction with local [S,align8(K)] coefficients."""
    global _COMBINE, _COMBINE_UDMA
    if _env_use_udma('combine'):
        if sync_buffer is None:
            raise ValueError("UDMA weighted combine requires the symmetric sync buffer")
        if _COMBINE_UDMA is None:
            _COMBINE_UDMA = torch.classes.AscendMoonEP.CombineUrma()
        try:
            method = _COMBINE_UDMA.compute_weighted
        except (AttributeError, RuntimeError) as exc:
            raise RuntimeError("UDMA weighted combine ABI unavailable; rebuild the SDK/kernel library") from exc
        method(hidden_buf, source_topk_weights_sk, sync_buffer, dst, dup_groups,
               dup_loffs, dup_counts, output_sh, num_tokens, num_valid_tokens,
               hidden_size, num_topk, world_size, rank)
        return
    if _COMBINE is None:
        _COMBINE = torch.classes.AscendMoonEP.Combine()
    try:
        method = _COMBINE.compute_weighted
    except (AttributeError, RuntimeError) as exc:
        raise RuntimeError("weighted combine ABI unavailable; rebuild the SDK/kernel library") from exc
    method(hidden_buf, source_topk_weights_sk, dst, dup_groups, dup_loffs,
           dup_counts, output_sh, num_tokens, num_valid_tokens, hidden_size,
           num_topk, world_size, rank)
