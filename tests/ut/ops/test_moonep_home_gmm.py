# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.moonep.home_gmm import HomeGmmRange


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_home_gmm_passes_real_activation_dtype_and_range(monkeypatch, mxfp4):
    runner = object.__new__(HomeGmmRange)
    runner.cores = 12
    # The wrapper validates the remaining layouts using CPU stand-ins.
    monkeypatch.setattr(runner, "_check_inputs", lambda *args: None)
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "moonep_home_gmm", op, raising=False)

    groups, rows, k, n = 3, 5, 128, 256
    counts = torch.tensor([2, 1, 2], dtype=torch.int64)
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    if mxfp4:
        monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 50)
        x = torch.empty(rows, k, dtype=torch.float8_e4m3fn)
        weight = torch.empty(groups, n, k // 2, dtype=torch.uint8)
        weight_scale = torch.empty(groups, n, k // 64, 2, dtype=torch.uint8).transpose(1, 2)
        x_scale = torch.empty(rows, k // 64, 2, dtype=torch.uint8)
        runner.mxfp4(x, weight, weight_scale, x_scale, counts, out, 1, 3)
        flags = False, False
    else:
        monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 29)
        x = torch.empty(rows, k, dtype=torch.bfloat16)
        weight = torch.empty(groups, n, k, dtype=torch.bfloat16).transpose(1, 2)
        weight_scale = x_scale = None
        runner.bf16(x, weight, counts, out, 1, 3)
        flags = True, True

    op.assert_called_once()
    args = op.call_args.args
    assert args[0] is x and args[1] is weight
    assert args[2] is weight_scale and args[3] is x_scale
    assert args[4] is counts and args[5] == (k, n, groups, 1, 3, runner.cores)
    assert args[6:8] == flags and args[8] is out
