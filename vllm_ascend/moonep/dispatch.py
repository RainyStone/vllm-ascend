"""Plan-driven MoonEP dispatch launch helpers for Ascend.

The public boundary mirrors ``moonep.dispatch.launch_dispatch``: callers pass
``ctx`` plus input tensors and a plan, while symmetric output tensors are owned
by the Buffer and looked up from ``ctx``.  The Ascend kernel fuses the remote
scatter and local duplicate expansion into one launch.
"""

from __future__ import annotations

import torch

from .planning import MoonEPCommPlan, _validated_routing_dimensions, validate_routing_plan, validate_tensor_layout


def _check_dispatch_inputs(
    ctx: dict,
    hidden_sh: torch.Tensor,
    route_weights_sk: torch.Tensor | None,
    plan: MoonEPCommPlan,
) -> None:
    if not isinstance(plan, MoonEPCommPlan):
        raise TypeError("plan must be a MoonEPCommPlan")

    required_ctx_keys = (
        "rank", "R", "E", "B", "S", "H", "K", "NvS", "kernels",
        "hidden_buf", "hidden_buf_local", "weights_buf", "weights_buf_local",
        "dispatch_sync_buffer",
    )
    missing = [key for key in required_ctx_keys if key not in ctx]
    if missing:
        raise KeyError(f"ctx is missing required keys: {missing}")

    S, H, K, NvS = _validated_routing_dimensions(ctx, "dispatch")
    if H % 8 != 0:
        raise ValueError("H must be a multiple of 8")
    if H * hidden_sh.element_size() > 128 * 1024:
        raise ValueError("one hidden row exceeds the 128 KiB dispatch UB capacity")

    validate_tensor_layout(hidden_sh, "hidden_sh", (S, H), torch.bfloat16, hidden_sh.device)
    if route_weights_sk is not None:
        validate_tensor_layout(
            route_weights_sk,
            "route_weights_sk",
            (S, K),
            torch.float32,
            hidden_sh.device,
        )

    validate_routing_plan(plan, ctx, hidden_sh.device)
    validate_tensor_layout(
        ctx["hidden_buf"],
        "ctx.hidden_buf",
        (NvS, H),
        torch.bfloat16,
        hidden_sh.device,
    )
    if route_weights_sk is not None:
        weights_buf = ctx["weights_buf"].view(torch.float32)
        validate_tensor_layout(
            weights_buf,
            "ctx.weights_buf(fp32 view)",
            (NvS,),
            torch.float32,
            hidden_sh.device,
        )


def launch_dispatch(
    ctx: dict,
    hidden_sh: torch.Tensor,
    route_weights_sk: torch.Tensor | None,
    plan: MoonEPCommPlan,
) -> None:
    """Launch fused scatter plus duplicate expansion into Buffer-owned SHMEM.

    Planning is intentionally outside this function.  ``plan`` must already
    contain canonical ``dst`` and the three duplicate tables.
    """
    _check_dispatch_inputs(ctx, hidden_sh, route_weights_sk, plan)
    dispatch_op = ctx["kernels"].get("dispatch")
    if dispatch_op is None:
        raise KeyError("ctx['kernels']['dispatch'] is required")
    dispatch_op.compute(ctx, hidden_sh, route_weights_sk, plan)


def materialize_dispatch_outputs(
    ctx: dict,
    *,
    with_weights: bool,
    zero_copy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return shared output aliases or copy them into ordinary NPU tensors."""
    hidden_local = ctx["hidden_buf_local"]
    weights_local = ctx["weights_buf_local"].view(torch.float32)
    if zero_copy:
        return hidden_local, weights_local if with_weights else None
    return (
        hidden_local.clone(),
        weights_local.clone() if with_weights else None,
    )
