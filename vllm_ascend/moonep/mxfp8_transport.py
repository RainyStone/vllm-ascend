# SPDX-License-Identifier: Apache-2.0
"""Byte-exact FP8/scale packets on the existing MTE/UDMA scatter protocol.

The 16-bit carrier is a view of bytes, never a float conversion. Only the
dispatch context uses carrier width; planning, model H and BF16 combine keep
the original geometry. Importing this module does not allocate device memory.
"""
from __future__ import annotations
import torch

MX_GROUP_SIZE = 32
MAX_HIDDEN_SIZE = 16384


def wire_geometry(hidden: int) -> tuple[int, int, int]:
    if hidden <= 0 or hidden > MAX_HIDDEN_SIZE or hidden % 1024:
        raise ValueError("MXFP8 wire requires H in 1024..16384, divisible by1024")
    scale_bytes = hidden // MX_GROUP_SIZE
    wire_bytes = hidden + scale_bytes
    return scale_bytes, wire_bytes, wire_bytes // 2


def carrier_view(storage, rows: int, hidden: int):
    """View the compact packet prefix of the original BF16 storage."""
    _, wire_bytes, carrier_width = wire_geometry(hidden)
    if storage.dtype != torch.bfloat16 or not storage.is_contiguous():
        raise ValueError("Carrier storage must be contiguous BF16")
    if storage.numel() * storage.element_size() < rows * wire_bytes:
        raise ValueError("Insufficient carrier storage")
    return storage.view(-1)[: rows * carrier_width].view(rows, carrier_width)


class Mxfp8Wire:
    def __init__(self):
        self.blocks = 32

    def _check(self, x, scale, wire):
        if x.ndim != 2 or x.dtype != torch.float8_e4m3fn or not x.is_contiguous():
            raise ValueError("Expected contiguous E4M3FN activations")
        rows, hidden = x.shape
        scale_bytes, _, carrier_width = wire_geometry(hidden)
        if scale.element_size() != 1 or not scale.is_contiguous() or scale.numel() != rows * scale_bytes:
            raise ValueError("Expected contiguous raw byte-sized group32 scales")
        if wire.dtype != torch.bfloat16 or not wire.is_contiguous() or tuple(wire.shape) != (rows, carrier_width):
            raise ValueError("Invalid packed carrier geometry")
        if x.device.type not in ("npu", "privateuseone") or any(t.device != x.device for t in (scale, wire)):
            raise ValueError("Wire tensors must be on the same NPU")
        return rows, hidden

    def pack(self, x, scale, wire):
        rows, hidden = self._check(x, scale, wire)
        if rows != 0:
            torch.ops._C_ascend.moonep_wire_pack(
                x, scale, rows, hidden, self.blocks, wire
            )

    def unpack(self, wire, x, scale):
        self._unpack(wire, x, scale, None)

    def unpack_bounded(self, wire, x, scale, rows_gm):
        """Read the valid row count on device and preserve the remaining rows."""
        if rows_gm.dtype != torch.int32 or rows_gm.numel() != 1 or not rows_gm.is_contiguous():
            raise ValueError("Row bound must be one contiguous int32")
        if rows_gm.device != x.device:
            raise ValueError("Row bound must live on the wire device")
        self._unpack(wire, x, scale, rows_gm)

    def _unpack(self, wire, x, scale, rows_gm):
        rows, hidden = self._check(x, scale, wire)
        if rows != 0:
            torch.ops._C_ascend.moonep_wire_unpack(
                wire, rows_gm, rows, hidden, self.blocks, x, scale
            )


class Mxfp8Transport:
    """One in-flight dispatch per Buffer; returned tensors expire at next dispatch."""

    def __init__(self, buffer, library_path=None, wire_storage=None):
        from .launchers import fused_mxfp8_dispatch_available

        ctx = buffer._require_ctx()
        buffer._ensure_shmem_views()
        self.buffer = buffer
        self.hidden = int(ctx["H"])
        self.capacity = int(ctx["S"])
        self.rows = int(ctx["NvS"])
        _, wire_bytes, carrier_width = wire_geometry(self.hidden)
        self.fused = (
            library_path is None
            and ctx.get("planning_skips_source_dup", False)
            and fused_mxfp8_dispatch_available()
        )
        self.wire = None if self.fused else Mxfp8Wire(library_path)
        device = ctx["hidden_buf"].device
        self.packet = None
        if not self.fused or ctx["_dispatch_use_udma"]:
            self.packet = (
                carrier_view(wire_storage, self.capacity, self.hidden)
                if wire_storage is not None
                else torch.empty(self.capacity, carrier_width, dtype=torch.bfloat16, device=device)
            )
        self.received = carrier_view(ctx["hidden_buf_local"], self.rows, self.hidden)
        self.wire_ctx = dict(ctx, H=carrier_width, hidden_buf=self.received, hidden_buf_local=self.received)
        self.activation = torch.empty(self.rows, self.hidden, dtype=torch.float8_e4m3fn, device=device)
        self.scales = None
        self.weights = None
        self.activation_logged = False
        self.wire_bytes = wire_bytes

    def dispatch(self, hidden, route_weights_sk, topk_experts_sk, tokens_per_expert, *, num_tokens=None, quantize=None):
        import torch_npu
        from .dispatch import launch_dispatch
        from .launchers import _env_use_udma
        from .planning import run_dispatch_planning

        ctx = self.buffer._require_ctx()
        if bool(_env_use_udma("dispatch")) != bool(ctx["_dispatch_use_udma"]):
            raise RuntimeError("Dispatch backend changed after Buffer initialization")

        valid_tokens = hidden.shape[0] if num_tokens is None else int(num_tokens)
        if (
            hidden.dtype != torch.bfloat16 or hidden.ndim != 2
            or hidden.shape[1] != self.hidden or not hidden.is_contiguous()
        ):
            raise ValueError("MXFP8 source must be contiguous BF16 [T,H]")
        if not 1 <= valid_tokens <= min(self.capacity, hidden.shape[0]):
            raise ValueError("Invalid real token bound")
        if (
            topk_experts_sk.dtype != torch.int32
            or not topk_experts_sk.is_contiguous()
            or topk_experts_sk.device != hidden.device
            or tuple(topk_experts_sk.shape) != (self.capacity, int(ctx["K"]))
        ):
            raise ValueError("Invalid topk shape/dtype")
        if (
            tokens_per_expert.dtype != torch.int32
            or not tokens_per_expert.is_contiguous()
            or tokens_per_expert.device != hidden.device
            or tokens_per_expert.numel() != int(ctx["E"])
        ):
            raise ValueError("Invalid planning compatibility vector")

        ctx["num_valid_tokens"] = valid_tokens
        self.wire_ctx["num_valid_tokens"] = valid_tokens
        plan, cu_seqlens = self.buffer._reused_plan_outputs(ctx)
        run_dispatch_planning(ctx, topk_experts_sk.reshape(-1), tokens_per_expert, cu_seqlens, plan)

        if quantize is None:
            quantized_hidden, activation_scales = torch_npu.npu_dynamic_mx_quant(
                hidden[:valid_tokens], dst_type=torch.float8_e4m3fn
            )
        else:
            quantized_hidden, activation_scales = quantize(hidden[:valid_tokens])
        if tuple(quantized_hidden.shape) != (valid_tokens, self.hidden):
            raise ValueError("Quantizer changed activation shape")
        scale_shape = (valid_tokens, self.hidden // 64, 2)
        if activation_scales.ndim == 2:
            activation_scales = activation_scales.reshape(scale_shape)
        if tuple(activation_scales.shape) != scale_shape:
            raise ValueError("Invalid group32 scale layout")
        if self.scales is None:
            self.scales = torch.empty(
                self.rows, self.hidden // 64, 2, dtype=activation_scales.dtype, device=hidden.device
            )
        if self.scales.dtype != activation_scales.dtype:
            raise ValueError("Quantizer scale dtype changed")

        # Both transport paths consume the unpack bound directly from device memory.
        row_bound = cu_seqlens.reshape(-1)[-1:]
        if self.fused:
            from .launchers import launch_fused_mxfp8_dispatch

            launch_fused_mxfp8_dispatch(
                self.wire_ctx, quantized_hidden, activation_scales, self.activation, self.scales,
                row_bound, self.packet, route_weights_sk, plan,
            )
        else:
            self.wire.pack(quantized_hidden, activation_scales, self.packet[:valid_tokens])
            launch_dispatch(self.wire_ctx, self.packet, route_weights_sk, plan)
            self.wire.unpack_bounded(self.received, self.activation, self.scales, row_bound)

        if route_weights_sk is not None:
            if self.weights is None:
                self.weights = torch.empty(self.rows, dtype=torch.float32, device=hidden.device)
            self.weights.copy_(ctx["weights_buf_local"].view(torch.float32))
        if not self.activation_logged:
            backend = "udma" if ctx["_dispatch_use_udma"] else "mte"
            print(
                f"[moonep-activation-transport r{ctx['rank']}] mode=mxfp8 backend={backend} "
                f"logical_h={self.hidden} carrier_h={self.wire_ctx['H']} row_bytes={self.wire_bytes} "
                f"scale_group=32 quant_once=1 fused_wire={int(self.fused)}",
                flush=True,
            )
            self.activation_logged = True

        # Return fresh views so dispose_tensor() can only repoint the caller's tensors.
        return (
            self.activation[:], self.scales[:], self.weights[:] if route_weights_sk is not None else None,
            cu_seqlens, plan,
        )
