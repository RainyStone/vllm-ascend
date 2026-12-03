"""Allocate VMM workspaces before collective SHMEM registration and resolve their symmetric addresses on demand."""

import torch

from ._common import SymBuffer
from .buffer_c import create_vmm_physical, map_to_sym_ptr


class KernelOp:
    """Base for MoonEP kernel operators.

    The migrated AscendC kernels consume the local symmetric bases from ``ctx``
    (the communication chunks — ``hidden_buf`` / ``weights_buf`` /
    ``barrier_buf`` — addressed via their shmem addresses) plus this op's
    symmetric workspace; they must never assume a cross-rank contiguous VA.
    """

    def __init__(self, ws_bytes: int, num_sms: int):
        # No 2 MiB alignment requirement on Ascend: any positive size is OK
        # (VMM granularity alignment is handled by create_vmm_physical).
        self._num_sms = num_sms
        self._ws_bytes = ws_bytes
        self._ws_tensor = None
        self._ws = None
        if ws_bytes > 0:
            # VMM 物理分配；对称地址在 sym_workspace() 懒解析。
            self._ws_tensor, _, _ = create_vmm_physical(
                [ws_bytes], torch.uint8, torch.npu.current_device())
        # Collective: all ranks allocate the same workspaces in the same order.
        self._destroyed = False

    @property
    def num_sms(self) -> int:
        return self._num_sms

    def sym_workspace(self) -> SymBuffer | None:
        """The op-owned symmetric workspace (device-RMA scratch), if any.

        返回 *翻译后* 的本地 shmem 对称地址（要求 buffer-backed shmem heap 已
        初始化、本 op workspace 已登记）。
        """
        if self._ws_tensor is None:
            return None
        if self._ws is None:
            sym = map_to_sym_ptr(self._ws_tensor.data_ptr(), 'op_workspace')
            self._ws = SymBuffer(sym, self._ws_bytes)
        return self._ws

    def destroy(self) -> None:
        """Collective: all ranks must destroy ops in the same order."""
        if not self._destroyed:
            if self._ws_tensor is not None:
                allocation = getattr(self._ws_tensor, '_vmm_allocation', None)
                if allocation is not None:
                    # VMM 逆操作（unmap -> release -> free_physical）。
                    allocation.destroy()
                self._ws_tensor = None
                self._ws = None
            self._destroyed = True
