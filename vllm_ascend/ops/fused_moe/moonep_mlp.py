# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert MLP computation for MoonEP expert slots."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.activation import AscendSwigluStepAndMul
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.moe_mlp import _unified_apply_activation
from vllm_ascend.quantization.quant_type import QuantType

_WEIGHT_FIELDS = MappingProxyType(
    {
        "w13_weight": "w1",
        "w2_weight": "w2",
        "w13_weight_scale": "w1_scale",
        "w2_weight_scale": "w2_scale",
        "w13_weight_scale_bias": "w1_scale_bias",
        "w2_weight_scale_bias": "w2_scale_bias",
        "w13_weight_offset": "w1_offset",
        "w2_weight_offset": "w2_offset",
    }
)


@dataclass(frozen=True, slots=True)
class SlotMLPLayerView:
    """Read-only weight source; the model's Parameters are never swapped per step."""

    original: object
    weights: MoEWeights

    def __getattr__(self, name):
        field = _WEIGHT_FIELDS.get(name)
        if field is not None:
            return getattr(self.weights, field)
        if name in ("w13_weight_list", "w2_weight_list", "w13_weight_scale_list", "w2_weight_scale_list"):
            # Split expert tensors have a different layout and are rejected
            # at layer registration. BF16's optional-list getter uses tensors.
            return None
        return getattr(self.original, name)


def _apply_gmm2(mci, quant_method, hidden, act_scale, out):
    """Use the regular quant hook or write BF16/FP8 GMM2 into the Combine shard."""
    mx = mci.quant.quant_type == QuantType.W4A8MXFP and hidden.dtype == torch.float8_e4m3fn
    bf16 = not mci.quant.is_quant and hidden.dtype == torch.bfloat16
    if out is None or mci.group_list_type != 1 or not (mx or bf16):
        return quant_method.apply_gmm2(mci, hidden, act_scale)

    weight = _one_tensor(mci.weights.w2, "w2")
    if not mx and mci.need_trans:
        weight = weight.transpose(1, 2)
    scale = _one_tensor(mci.weights.w2_scale, "w2_scale") if mx else None
    # MoonEP rejects expert bias at layer registration.
    torch.ops._C_ascend.moonep_gmm2_out(hidden, weight, scale, act_scale, None, mci.group_list.long(), out)
    return out


def apply_slot_mlp(
    slot_input: MoEMlpComputeInput, quant_method, *, combine_output=None, record_before_gmm2: bool = False
):
    if getattr(quant_method, "use_expert_weight_list", False):
        raise NotImplementedError("MoonEP Slot does not support split expert weight lists")
    if slot_input.lora_context is not None:
        raise NotImplementedError("MoonEP Slot does not support MoE LoRA")
    if quant_method.supports_fused_activation(slot_input.activation):
        hidden_states, act_out_scale = quant_method.apply_gmm1_act_quant(slot_input)
    else:
        hidden_states = quant_method.apply_gmm1(slot_input)
        if slot_input.activation == MoEActivation.SWIGLUSTEP:
            hidden_states = AscendSwigluStepAndMul.swiglustep_forward(
                hidden_states, limit=slot_input.swiglu_limit or 7.0
            )
        else:
            hidden_states = _unified_apply_activation(slot_input, hidden_states, quant_method)
        hidden_states, act_out_scale = quant_method.apply_act_quant(slot_input, hidden_states)

    before_gmm2_evt = torch.npu.current_stream().record_event() if record_before_gmm2 else None
    return _apply_gmm2(slot_input, quant_method, hidden_states, act_out_scale, combine_output), before_gmm2_evt


def _one_tensor(value, name):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"GMM2 requires one {name} tensor")
        return value[0]
    return value
