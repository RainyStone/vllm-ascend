"""Buffer geometry and symmetric workspace handles for the MoonEP runtime."""

from __future__ import annotations

import math

import torch


ACLSHMEM_DATA_OP_MTE = 0x01
ACLSHMEM_DATA_OP_UDMA = 0x08


class SymBuffer:
    """对称内存句柄（addr + length），替代 shmem.core.utils.Buffer。"""

    __slots__ = ("addr", "length")

    def __init__(self, addr: int, length: int):
        self.addr = int(addr)
        self.length = int(length)


# Round the per-rank heap estimate to the SHMEM large-page size.
SHMEM_LARGE_PAGE = 2 * 1024 * 1024

BF16_BYTES = 2

# Barrier signal words per rank (dedicated symmetric ``barrier_buf`` chunk).
BARRIER_SLOTS = 3


def planning_symmetric_workspace_nbytes(E: int, NvS: int, R: int) -> int:
    """Bytes of Planning's per-rank symmetric communication workspace.

    The regions hold local TPE, source-side duplicate payload metadata and the
    compact duplicate results exchanged between ranks. All offsets are aligned
    to 32 bytes, matching the host launcher and device kernel layout.
    """
    align_elems = 8

    def align_up(value: int) -> int:
        return ((value + align_elems - 1) // align_elems) * align_elems

    dup_rank_counts_off = align_up(E)
    # Count and prefix exchanges each reserve one 32-byte slot per peer.
    # Payload completion reserves one flag per source rank.
    dup_payload_done_off = dup_rank_counts_off + 2 * R * align_elems
    dup_groups_off = dup_payload_done_off + align_up(R)
    dup_loffs_off = dup_groups_off + align_up(NvS * 3)
    return (dup_loffs_off + align_up(NvS)) * 4


def compute_shmem_mem_size(
    S: int,
    H: int,
    K: int,
    E: int,
    H_prime: int,
    num_ep_ranks: int,
    *,
    op_ws_bytes: int = 0,
    num_prefetch_slots: int = 3,
    owner_weight_bytes: int = 0,
) -> int:
    """Estimate per-rank bytes for communication buffers, workspace, and weights.

    Include planning scratch, any explicitly reserved per-op workspace,
    and the requested prefetch slots, then round to a SHMEM large page. Buffer-backed runtime
    initialization uses the registered VMM descriptors for actual allocation.
    """
    R = num_ep_ranks
    assert E % R == 0, f"E ({E}) must be divisible by R ({R})"
    B = E // R
    NvS = S * K

    buffer_chunks = (
        NvS * H * BF16_BYTES       # hidden_buf (bf16)
        + NvS * 4                  # weights_buf (int32)
        + BARRIER_SLOTS * 4        # barrier_buf (int32)
        + R * 16 * 6 * 512         # dispatch_sync_buffer 的 Token 控制区
        + 16 * 4 * 512             # 16 个 Token AIV 的四轮本地同步区
    )
    op_workspaces = planning_symmetric_workspace_nbytes(E, NvS, R) + 2 * op_ws_bytes
    prefetch = num_prefetch_slots * B * H * H_prime * BF16_BYTES

    total = (
        buffer_chunks + op_workspaces + prefetch
        + int(owner_weight_bytes)
    )
    return ((total + SHMEM_LARGE_PAGE - 1) // SHMEM_LARGE_PAGE) * SHMEM_LARGE_PAGE


def _contiguous_strides(shape):
    if len(shape) == 0:
        return ()
    strides = [1]
    for d in reversed(shape[1:]):
        strides.insert(0, strides[0] * d)
    return tuple(strides)


def create_sym_tensor_from_ptr(
    ptr, shape, dtype: torch.dtype, device, stride=None, storage_offset=None, *, nbytes=None, npu_format=None
) -> torch.Tensor:
    """Wrap a device allocation whose lifetime is managed by the caller.

    Supply the physical byte extent and NPU format for packed or strided weights.
    Dense buffers use their logical size and the default format.
    """
    import torch_npu

    if not isinstance(ptr, int):
        raise TypeError(f"ptr must be an int address, got {type(ptr).__name__}")
    if ptr <= 0:
        raise ValueError(f"ptr must be positive, got {ptr}")
    shape = tuple(int(d) for d in shape)
    if any(d < 0 for d in shape):
        raise ValueError(f"shape dims must be non-negative, got {shape}")
    if stride is None:
        stride = _contiguous_strides(shape)
    if storage_offset is None:
        storage_offset = 0
    if nbytes is None:
        nbytes = math.prod(shape) * dtype.itemsize
    if not isinstance(device, torch.device):
        device = torch.device(device)
    metadata = {
        "data_ptr": int(ptr),
        "device": device,
        "nbytes": int(nbytes),
        "dtype": dtype,
        "size": list(shape),
        "stride": [int(s) for s in stride],
        "storage_offset": int(storage_offset),
    }
    if npu_format is not None:
        metadata["npu_format"] = int(npu_format)
    storage = torch_npu._C._construct_storage_from_data_pointer(
        metadata["data_ptr"], metadata["device"], metadata["nbytes"])
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        metadata, storage)


def record_barrier_round(ctx: dict) -> None:
    """Record a compatibility barrier round. This hook only updates host bookkeeping."""
    ctx['_barrier_round'] = int(ctx.get('_barrier_round', 0)) + 1
