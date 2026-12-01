"""Host-side symmetric-memory sizing, address views, and RMA operations."""

from __future__ import annotations

import torch

from ._C import acl_shmem_putmem, acl_shmem_getmem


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


def sym_view(buf: SymBuffer, byte_off: int, nbytes: int) -> SymBuffer:
    """Address a byte range relative to the local symmetric allocation."""
    return SymBuffer(buf.addr + byte_off, nbytes)


def tensor_buffer(t: torch.Tensor) -> SymBuffer:
    """Wrap tensor storage for host RMA. The caller retains ownership."""
    return SymBuffer(t.data_ptr(), t.numel() * t.element_size())


def sym_put(local_chunk: torch.Tensor, byte_off: int, src: SymBuffer, pe: int, stream: int) -> None:
    """Enqueue a write to a peer at the byte offset within a symmetric chunk."""
    acl_shmem_putmem(local_chunk.data_ptr() + byte_off, src.addr, src.length, pe, stream)


def sym_get(local_chunk: torch.Tensor, byte_off: int, dst: SymBuffer, pe: int, stream: int) -> None:
    """Enqueue a read from a peer at the byte offset within a symmetric chunk."""
    acl_shmem_getmem(dst.addr, local_chunk.data_ptr() + byte_off, dst.length, pe, stream)


def sym_get_into(
    local_chunk: torch.Tensor, byte_off: int, dst_tensor: torch.Tensor, pe: int, stream: int
) -> None:
    """Read into a tensor on the given stream. The caller orders subsequent access."""
    sym_get(local_chunk, byte_off, tensor_buffer(dst_tensor), pe, stream)


def sym_put_from(
    local_chunk: torch.Tensor, byte_off: int, src_tensor: torch.Tensor, pe: int, stream: int
) -> None:
    """Write from a tensor on the given stream. The caller orders subsequent access."""
    sym_put(local_chunk, byte_off, tensor_buffer(src_tensor), pe, stream)


def cross_rank_barrier(ctx: dict, stream: int) -> None:
    """Host-side cross-rank barrier（dispatch/combine 的 inter_rank_sync）。

    **当前为 no-op**：host-blocking 跨 rank 集体（无论 shmem ``acl_shmem_barrier_all``
    还是 ``torch.distributed.barrier``）在 buffer-backed + 异步流（comm stream）场景
    下都容易卡死（等待 pending RMA / 非默认 stream 上的 HCCL 集体互相等待）。跨卡
    RMA 的顺序由 kernel 内 grid_sync 与调用方的 ``torch.npu.synchronize()`` /
    ``dist.barrier`` 保证。
    ``stream`` / ``_barrier_round`` 保留兼容。
    """
    ctx['_barrier_round'] = int(ctx.get('_barrier_round', 0)) + 1
