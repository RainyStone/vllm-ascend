"""Launch the registered MoonEP operators and expose stage-level entry points."""

import os

import torch

from ._common import record_barrier_round


def _env_use_udma(name: str) -> bool:
    key = f'ASCEND_MOONEP_{name.upper()}_USE_UDMA'
    return os.environ.get(key, '0').strip().lower() in ('1', 'true', 'yes', 'on')


def planning_workspace_sizes(
    num_tokens: int,
    num_topk: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    world_size: int,
    core_num: int,
) -> tuple[int, int]:
    local_elements = int(
        torch.ops._C_ascend.moonep_planning_local_workspace_elements(
            num_tokens,
            num_topk,
            num_experts,
            world_size,
            core_num,
        )
    )
    symmetric_bytes = int(
        torch.ops._C_ascend.moonep_planning_symmetric_workspace_bytes(
            num_experts,
            num_max_tokens_per_rank,
            world_size,
        )
    )
    return local_elements, symmetric_bytes


def planning_capabilities() -> tuple[bool, bool]:
    """Return native local-count support and the effective source-dedup policy."""
    return True, torch.ops._C_ascend.moonep_planning_skips_source_dup()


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
    local_counts: torch.Tensor | None,
) -> None:
    torch.ops._C_ascend.moonep_planning(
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
        local_counts,
    )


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
    torch.ops._C_ascend.moonep_dispatch.default(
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
    dispatch = getattr(torch.ops._C_ascend, "moonep_dispatch", None)
    return hasattr(dispatch, "mxfp8")


def launch_fused_mxfp8_dispatch(
    ctx, activation, input_scales, output, output_scales, row_bound,
    packed_input, route_weights, plan,
) -> None:
    weights_buf = ctx["weights_buf"].view(torch.float32) if route_weights is not None else None
    torch.ops._C_ascend.moonep_dispatch.mxfp8(
        activation, input_scales, output, output_scales, row_bound, packed_input, route_weights,
        plan.dst, plan.dup_groups, plan.dup_loffs, plan.dup_counts,
        ctx["hidden_buf"], weights_buf, ctx["dispatch_sync_buffer"],
        int(ctx["S"]), int(ctx["num_valid_tokens"]), int(ctx["K"]),
        int(ctx["R"]), int(ctx["rank"]), bool(ctx["_dispatch_use_udma"]),
    )


def launch_planning(ctx: dict, topk_flat, tokens_per_expert, cu_seqlens, plan) -> None:
    """Populate the caller's routing plan and expert prefix sums."""
    ctx["kernels"]["planning"].compute(ctx, topk_flat, tokens_per_expert, cu_seqlens, plan)


def launch_dispatch(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    *,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Scatter with the supplied plan. The optional flags are API compatibility arguments."""
    ctx["kernels"]["dispatch"].compute(ctx, hidden_sh, route_weights_sk, plan)


def launch_inter_rank_sync(ctx: dict) -> None:
    """Record the stage boundary for callers using the standalone launchers."""
    record_barrier_round(ctx)


def launch_prefetch(
    remote_expert: torch.Tensor,
    prefetch_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    num_sms: int,
) -> torch.Tensor:
    """Prefetch selected expert weights into the provided Slot tensor."""
    assert remote_expert.dtype == torch.bfloat16
    assert remote_expert.ndim == 3
    assert prefetch_buffers.dtype == torch.bfloat16
    assert prefetch_buffers.is_contiguous() and prefetch_buffers.ndim == 3
    assert experts_to_copy.dtype == torch.int32
    assert experts_to_copy.is_contiguous() and experts_to_copy.ndim == 1
    assert remote_expert.device == prefetch_buffers.device
    assert remote_expert.device == experts_to_copy.device
    assert prefetch_buffers.shape[0] == experts_to_copy.numel()
    assert remote_expert.shape[1:] == prefetch_buffers.shape[1:]
    assert isinstance(num_sms, int) and num_sms > 0

    return torch.ops._C_ascend.moonep_prefetch(
        remote_expert, prefetch_buffers, experts_to_copy, _env_use_udma("prefetch")
    )


class PrefetchWeight:
    """Compatibility wrapper for callers of the original Python package API."""

    def __init__(self, local_mem_size: int):
        pass

    def compute(self, remote_expert, prefetch_buffers, experts_to_copy, num_experts, num_sms, instance_id, use_udma):
        if num_experts != remote_expert.size(0):
            raise RuntimeError("num_experts must equal remote_expert.shape[0]")
        return torch.ops._C_ascend.moonep_prefetch(remote_expert, prefetch_buffers, experts_to_copy, use_udma)

    def destroy(self):
        pass
