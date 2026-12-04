# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.forward_context import override_forward_context

from vllm_ascend.ops.fused_moe import moonep_comm


@pytest.mark.parametrize("use_mxfp8", [False, True], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize(
    ("capabilities", "weight_on_input", "send_weights"),
    [
        ({"planning_skips_source_dup": True}, False, False),
        ({"planning_skips_source_dup": True}, True, True),
        ({"planning_skips_source_dup": False}, False, True),
        ({}, False, True),
    ],
    ids=["no-dedup", "input-weighting", "dedup", "old-sdk"],
)
@pytest.mark.parametrize("planner_counts", [True, False], ids=["native-counts", "prefix-counts"])
def test_moonep_dispatch_metadata(monkeypatch, use_mxfp8, capabilities, weight_on_input, send_weights, planner_counts):
    expected_counts = torch.tensor([3, 0, 4], dtype=torch.int64)
    cu = torch.tensor([0, 0, 3, 3, 7], dtype=torch.int32)
    plan = SimpleNamespace(local_counts=expected_counts) if planner_counts else SimpleNamespace()
    rows = torch.zeros(8, 16, dtype=torch.bfloat16)
    scales = torch.zeros(8, 2, dtype=torch.uint8)
    dispatch = Mock(return_value=(rows, None, cu, plan))
    dispatch_mxfp8 = Mock(return_value=(rows, scales, None, cu, plan))
    combine = Mock(return_value=(rows, None, None))
    buffer = SimpleNamespace(
        _require_ctx=lambda: capabilities,
        dispatch=dispatch,
        dispatch_mxfp8=dispatch_mxfp8,
        combine_weighted=combine,
    )
    pads = {
        "hidden": torch.zeros(4, 16, dtype=torch.bfloat16),
        "topk": torch.zeros(4, 2, dtype=torch.int32),
        "combine_route": torch.zeros(4, 8, dtype=torch.float32),
    }
    monkeypatch.setattr(moonep_comm, "_SCRATCH", {})
    monkeypatch.setattr(moonep_comm, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    monkeypatch.setattr(moonep_comm, "_moonep_dispatch_transport", lambda *_: "mxfp8" if use_mxfp8 else "bf16")
    monkeypatch.setattr(moonep_comm, "get_moonep_tokens_capacity", lambda: 4)
    monkeypatch.setattr(moonep_comm, "_select_buffer_for_step", lambda *_: (buffer, 4, pads))
    ep_group = Mock(return_value=SimpleNamespace(world_size=2, rank_in_group=1))
    monkeypatch.setattr(moonep_comm, "get_ep_group", ep_group)

    dispatcher = object.__new__(moonep_comm.TokenDispatcherWithMoonEP)
    dispatcher.num_experts = 4
    dispatcher.top_k = 2
    dispatcher._logged_transports = set()
    original_weights = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    topk = torch.tensor([[0, 1], [2, 3]])
    inputs = SimpleNamespace(
        hidden_states=torch.zeros(2, 16, dtype=torch.bfloat16),
        topk_weights=original_weights,
        topk_ids=topk,
        quant=SimpleNamespace(quant_type=object()),
        routing=SimpleNamespace(apply_router_weight_on_input=weight_on_input),
    )
    out = dispatcher.token_dispatch(inputs)
    selected, skipped = (dispatch_mxfp8, dispatch) if use_mxfp8 else (dispatch, dispatch_mxfp8)
    selected.assert_called_once()
    skipped.assert_not_called()
    _, dispatched_weights, expert_ids, _ = selected.call_args.args
    torch.testing.assert_close(expert_ids[:2], topk.to(torch.int32))
    if send_weights:
        torch.testing.assert_close(dispatched_weights[:2], original_weights)
    else:
        assert dispatched_weights is None
        assert "route" not in pads

    torch.testing.assert_close(out.group_list, expected_counts)
    if planner_counts:
        assert out.group_list is expected_counts
        ep_group.assert_not_called()
        assert "cu_pad" not in moonep_comm._SCRATCH[(4, 2, 16)]
    else:
        ep_group.assert_called_once()
    assert out.group_list_type == 1
    assert out.combine_metadata.group_list is out.group_list
    if use_mxfp8:
        torch.testing.assert_close(out.dynamic_scale, scales)
    else:
        assert out.dynamic_scale is None

    assert dispatcher.token_combine(rows, out.combine_metadata).shape == inputs.hidden_states.shape
    assert combine.call_args.kwargs["row_counts"] is out.group_list
    # GMM2 can write the whole symmetric shard. Its Combine still synchronizes ranks,
    # but neither publishes the result nor consumes the device-side prefix counts.
    buffer.combine_output = rows
    assert dispatcher.token_combine(rows, out.combine_metadata).shape == inputs.hidden_states.shape
    assert combine.call_args.kwargs["zero_copy"]
    assert combine.call_args.kwargs["inter_rank_sync"]
    assert "fused_publish" not in combine.call_args.kwargs
    assert "row_counts" not in combine.call_args.kwargs
    source_weights = combine.call_args.kwargs["source_topk_weights_sk"]
    assert source_weights.dtype == torch.float32
    torch.testing.assert_close(source_weights[:2, :2], original_weights)
    torch.testing.assert_close(source_weights[:, 2:], torch.zeros(4, 6))


@pytest.mark.parametrize("tiers", [(16, 32, 64, 128, 256, 512, 4608, 8704, 12800, 16384), (16384,), (128, 16384)])
@pytest.mark.parametrize(
    ("local_counts", "has_dp_metadata", "shared_max", "expected"),
    [
        ([0] * 8, True, 0, 16),
        ([16, 1] * 4, True, 16, 16),
        ([1, 17] * 4, True, 17, 32),
        ([32, 1] * 4, True, 32, 32),
        ([1, 33] * 4, True, 33, 64),
        ([64, 1] * 4, True, 64, 64),
        ([1, 65] * 4, True, 65, 128),
        ([128, 1] * 4, True, 128, 128),
        ([1, 129] * 4, True, 129, 256),
        ([4096, 1] * 4, True, 4096, 4608),
        ([1, 16000] * 4, True, 16000, 16384),
        ([1, 129] * 4, False, None, 16384),
        ([1, 129] * 4, True, None, 16384),
    ],
)
def test_moonep_selects_same_capacity_across_ranks(
    monkeypatch, tiers, local_counts, has_dp_metadata, shared_max, expected
):
    monkeypatch.setattr(moonep_comm, "get_dp_group", lambda: SimpleNamespace(world_size=len(local_counts)))
    key = (256, 6, 4096)
    expected = next(tier for tier in tiers if tier >= expected)
    pool = {tier: object() for tier in tiers}
    runtime = SimpleNamespace(_ensure_initialized=lambda: None, _buffers={key: pool}, _pads={key: {}})
    monkeypatch.setattr(moonep_comm, "_MOONEP_RUNTIME", runtime)
    monkeypatch.setattr(moonep_comm, "_GEO_CACHE", {})
    for tokens in local_counts:
        # Without DP metadata the producer can only supply the local count.
        value = shared_max if has_dp_metadata else tokens
        ctx = SimpleNamespace(
            dp_metadata=object() if has_dp_metadata else None,
            additional_kwargs={"max_tokens_across_dp": value},
        )
        with override_forward_context(ctx):
            buffer, capacity, _ = moonep_comm._select_buffer_for_step(*key, tokens)
        assert capacity == expected
        assert buffer is pool[expected]


@pytest.mark.parametrize("use_udma", [False, True], ids=["mte", "udma"])
@pytest.mark.parametrize("skip_dedup", [False, True], ids=["dedup", "no-dedup"])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_mxfp8_transport_fuses_source_dedup(monkeypatch, use_udma, skip_dedup, zero_copy):
    from vllm_ascend.moonep import launchers, planning
    from vllm_ascend.moonep.mxfp8_transport import Mxfp8Transport

    capacity, top_k, hidden = 4, 2, 1024
    storage = torch.empty(capacity * top_k, hidden, dtype=torch.bfloat16)
    ctx = {
        "H": hidden,
        "S": capacity,
        "K": top_k,
        "E": 4,
        "NvS": capacity * top_k,
        "planning_skips_source_dup": skip_dedup,
        "_dispatch_use_udma": use_udma,
        "hidden_buf": storage,
        "hidden_buf_local": storage,
        "rank": 0,
    }
    plan = object()
    prefix = torch.tensor([0, 2, 4], dtype=torch.int32)
    buffer = SimpleNamespace(
        _require_ctx=lambda: ctx,
        _ensure_shmem_views=lambda: None,
        _reused_plan_outputs=lambda _: (plan, prefix),
    )
    monkeypatch.setattr(launchers, "fused_mxfp8_dispatch_available", lambda: True)
    monkeypatch.setattr(launchers, "_env_use_udma", lambda _: use_udma)
    monkeypatch.setattr(planning, "run_dispatch_planning", Mock())
    launch_fused = Mock()
    monkeypatch.setattr(launchers, "launch_fused_mxfp8_dispatch", launch_fused)

    transport = Mxfp8Transport(buffer)
    hidden_states = torch.zeros(2, hidden, dtype=torch.bfloat16)
    topk = torch.zeros(capacity, top_k, dtype=torch.int32)
    expert_counts = torch.zeros(ctx["E"], dtype=torch.int32)
    activation = torch.zeros(2, hidden, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(2, hidden // 64, 2, dtype=torch.uint8)
    output, output_scales, *_ = transport.dispatch(
        hidden_states, None, topk, expert_counts, quantize=lambda _: (activation, scales), zero_copy=zero_copy
    )
    assert output.is_contiguous() and output_scales.is_contiguous()
    assert (output.data_ptr() == storage.data_ptr()) == zero_copy
    assert (output_scales.data_ptr() == storage.data_ptr() + capacity * top_k * hidden) == zero_copy

    launch_fused.assert_called_once()
    args = launch_fused.call_args.args
    assert (args[6] is not None) == use_udma
    assert torch.equal(args[5], prefix[-1:])
    assert args[-1] is plan


def test_mxfp8_transport_requires_fused_dispatch(monkeypatch):
    from vllm_ascend.moonep import launchers
    from vllm_ascend.moonep.mxfp8_transport import Mxfp8Transport

    monkeypatch.setattr(launchers, "fused_mxfp8_dispatch_available", lambda: False)
    with pytest.raises(RuntimeError, match="fused Dispatch support"):
        Mxfp8Transport(SimpleNamespace())


def test_mxfp8_dispatch_rejects_legacy_wire_library():
    from vllm_ascend.moonep import Buffer

    with pytest.raises(ValueError, match="Omit wire_library"):
        Buffer.dispatch_mxfp8(SimpleNamespace(), None, wire_library="old.so")
