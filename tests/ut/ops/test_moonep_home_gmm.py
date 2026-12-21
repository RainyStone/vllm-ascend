# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_gmm2_without_symmetric_destination_uses_the_layer_quant_hook(mxfp4):
    from vllm_ascend.ops.fused_moe.moonep_mlp import _apply_gmm2
    from vllm_ascend.quantization.quant_type import QuantType

    hidden = torch.empty(4, 64, dtype=torch.float8_e4m3fn if mxfp4 else torch.bfloat16)
    scale = torch.empty(4, 2, dtype=torch.uint8) if mxfp4 else None
    mci = SimpleNamespace(quant=SimpleNamespace(quant_type=QuantType.W4A8MXFP if mxfp4 else None, is_quant=mxfp4))
    method = Mock()
    assert _apply_gmm2(mci, method, hidden, scale, None) is method.apply_gmm2.return_value
    method.apply_gmm2.assert_called_once_with(mci, hidden, scale)


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_gmm2_uses_the_symmetric_destination(monkeypatch, mxfp4):
    from vllm_ascend.ops.fused_moe.moonep_mlp import _apply_gmm2
    from vllm_ascend.quantization.quant_type import QuantType

    groups, rows, k, n = 2, 4, 64, 128
    x = torch.empty(rows, k, dtype=torch.float8_e4m3fn if mxfp4 else torch.bfloat16)
    w = torch.empty(groups, n, k // 2 if mxfp4 else k, dtype=torch.uint8 if mxfp4 else torch.bfloat16)
    ws = torch.empty(groups, n, 2, dtype=torch.uint8) if mxfp4 else None
    xs = torch.empty(rows, 2, dtype=torch.uint8) if mxfp4 else None
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    mci = SimpleNamespace(
        group_list=torch.tensor([1, 3], dtype=torch.int32),
        group_list_type=1,
        need_trans=not mxfp4,
        quant=SimpleNamespace(quant_type=QuantType.W4A8MXFP if mxfp4 else None, is_quant=mxfp4),
        weights=MoEWeights(w1=torch.empty(0), w2=w.transpose(1, 2) if mxfp4 else w, w2_scale=ws),
    )
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "moonep_gmm2_out", op, raising=False)
    method = Mock()
    assert _apply_gmm2(mci, method, x, xs, out) is out
    src, weight, weight_scale, act_scale, bias, counts, destination = op.call_args.args
    assert src is x and destination is out and weight.data_ptr() == w.data_ptr()
    assert weight.shape == (groups, k // 2 if mxfp4 else k, n)
    assert weight_scale is ws and act_scale is xs and bias is None
    torch.testing.assert_close(counts, mci.group_list.long())
    method.apply_gmm2.assert_not_called()
