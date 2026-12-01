"""
KernelOp subclasses for MoonEP.

These mirror the ``ascend_deepep`` op-object pattern (op constructed at Buffer
init, ``compute`` invoked on demand) while exposing MoonEP's contracts. Each op
launches its Ascend implementation through ``launchers``. The former
dispatch-epilogue / combine-prologue steps are folded into ``DispatchOp`` and
``CombineOp`` respectively, so no dedicated ops remain for them.
"""

import torch

from .kernel_op import KernelOp
from .launchers import (
    launch_combine_op,
    launch_combine_weighted_op,
    launch_dispatch_op,
    launch_dispatch_profile_op,
    launch_planning_op,
    launch_prefetch,
)


def _validate_tensor_inputs(op_name, tensors):
    """Validate the shape and dtype of each supplied kernel input."""
    for name, tensor, shape, dtype in tensors:
        if tensor is None:
            continue
        if shape is not None and tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"{op_name}: {name} expected shape {list(shape)}, got {list(tensor.shape)}")
        if tensor.dtype != dtype:
            raise ValueError(f"{op_name}: {name} expected dtype {dtype}, got {tensor.dtype}")


def _num_valid_tokens(ctx) -> int:
    """Real (pre-pad) token count for this call; 0 = legacy full-capacity."""
    return int(ctx.get("num_valid_tokens", 0) or 0)


class PlanningOp(KernelOp):
    """Build the same communication plan independently on every rank.

    ``tokens_per_expert`` is retained for MoonEP API compatibility. The kernel
    computes local expert counts from ``topk_flat`` and all-gathers them before
    balancing, so the compatibility tensor is validated but not consumed.
    """

    def compute(self, ctx, topk_flat, tokens_per_expert, cu_seqlens, plan,
                shmem_instance_id: int = 0):
        rank = int(ctx["rank"])
        R = int(ctx["R"])
        S = int(ctx["S"])
        K = int(ctx["K"])
        E = int(ctx["E"])
        B = int(ctx["B"])
        N = S * K
        NvS = int(ctx["NvS"])
        _validate_tensor_inputs(
            "PlanningOp",
            tensors=(
                ("topk_flat(topk_idx)", topk_flat, [N], torch.int32),
                ("tokens_per_expert", tokens_per_expert, [E], torch.int32),
                ("cu_seqlens", cu_seqlens, [E + B], torch.int32),
                ("plan.dst", plan.dst, [N], torch.int32),
                ("plan.experts_to_copy", plan.experts_to_copy, [R, B], torch.int32),
                ("plan.dup_groups", plan.dup_groups, [NvS, 3], torch.int32),
                ("plan.dup_loffs", plan.dup_loffs, [NvS], torch.int32),
                ("plan.dup_counts", plan.dup_counts, [2], torch.int32),
                ("ctx.planning_workspace", ctx["planning_workspace"], None, torch.int32),
            ),
        )

        workspace = self.sym_workspace()
        if workspace is None:
            raise RuntimeError("PlanningOp requires a symmetric workspace")
        launch_planning_op(
            topk_flat,
            plan.dst,
            cu_seqlens,
            plan.experts_to_copy,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            ctx["planning_workspace"],
            int(workspace.addr),
            int(workspace.length),
            S,
            _num_valid_tokens(ctx),
            K,
            E,
            NvS,
            B,
            int(ctx.get("planning_num_sms", self.num_sms)),
            rank,
            R,
            local_counts=plan.local_counts,
        )


def _launch_dispatch_from_plan(launch_op, ctx, hidden_sh, route_weights_sk, plan, *profile_output):
    weights_buf = (
        ctx["weights_buf"].view(torch.float32)
        if route_weights_sk is not None else None
    )
    launch_op(
        hidden_sh,
        route_weights_sk,
        plan.dst,
        plan.dup_groups,
        plan.dup_loffs,
        plan.dup_counts,
        ctx["hidden_buf"],
        weights_buf,
        ctx["dispatch_sync_buffer"],
        *profile_output,  # Only the profiling ABI takes a counter buffer before S.
        int(ctx["S"]),
        _num_valid_tokens(ctx),
        int(ctx["H"]),
        int(ctx["K"]),
        int(ctx["R"]),
        int(ctx["rank"]),
    )


class DispatchOp(KernelOp):
    """Scatter activations and optional route weights using the tables produced by planning."""

    def compute(self, ctx, hidden_sh, route_weights_sk, plan, build_dedup_map=True,
                shmem_instance_id: int = 0):
        _launch_dispatch_from_plan(launch_dispatch_op, ctx, hidden_sh, route_weights_sk, plan)

    def compute_profile(self, ctx, hidden_sh, route_weights_sk, plan,
                        profile_cycles, build_dedup_map=True,
                        shmem_instance_id: int = 0):
        _launch_dispatch_from_plan(
            launch_dispatch_profile_op, ctx, hidden_sh, route_weights_sk, plan, profile_cycles
        )


class CombineOp(KernelOp):
    """Gather expert rows and reduce them to token order using the selected transport."""

    def compute(self, ctx, output_sh, plan, output_sk=None,
                shmem_instance_id: int = 0):
        weight_buf = (
            ctx["weights_buf"].view(torch.float32)
            if output_sk is not None else None
        )
        launch_combine_op(
            ctx["hidden_buf"],
            weight_buf,
            ctx["combine_sync_buffer"],
            plan.dst,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            output_sh,
            output_sk,
            int(ctx["S"]),
            _num_valid_tokens(ctx),
            int(ctx["H"]),
            int(ctx["K"]),
            int(ctx["R"]),
            int(ctx["rank"]),
        )

    def compute_weighted(self, ctx, output_sh, plan, source_topk_weights_sk):
        launch_combine_weighted_op(
            ctx["hidden_buf"], source_topk_weights_sk, plan.dst,
            plan.dup_groups, plan.dup_loffs, plan.dup_counts, output_sh,
            int(ctx["S"]), _num_valid_tokens(ctx), int(ctx["H"]),
            int(ctx["K"]), int(ctx["R"]), int(ctx["rank"]),
            sync_buffer=ctx["combine_sync_buffer"],
        )


class PrefetchOp(KernelOp):
    """Fetch selected Home weights into local Slots. An expert ID of -1 leaves its Slot unused."""

    def compute(self, ctx, weight_home, weight_slots, experts_to_copy,
                shmem_instance_id: int = 0):
        E = int(ctx["E"])
        B = int(ctx["B"])
        H = int(weight_home.shape[1])
        H_prime = int(weight_home.shape[2])
        _validate_tensor_inputs(
            "PrefetchOp",
            tensors=(
                ("weight_home(remote_expert)", weight_home, [E, H, H_prime], torch.bfloat16),
                ("weight_slots", weight_slots, [B, H, H_prime], torch.bfloat16),
                ("experts_to_copy", experts_to_copy, [B], torch.int32),
            ),
        )
        return launch_prefetch(
            weight_home,
            weight_slots,
            experts_to_copy,
            self.num_sms,
        )
