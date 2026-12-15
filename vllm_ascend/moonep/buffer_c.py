"""SHMEM bootstrap, collective VMM registration, and non-owning views over NPU storage."""

from __future__ import annotations

import math
from contextlib import suppress

import torch

from ._C import (
    acl_shmem_finalize,
    acl_shmem_get_buffer_ptr,
    acl_shmem_init_with_buffers,
    acl_shmem_init_with_buffers_ip_port,
    acl_vmm_alloc_source,
    acl_vmm_free_source,
    # CANN VMM（aclrt* 物理分配 + shareable VA）
    acl_vmm_granularity,
    acl_vmm_map,
    acl_vmm_release,
    acl_vmm_reserve,
    acl_vmm_set_access,
    acl_vmm_unmap,
)
from ._common import ACLSHMEM_DATA_OP_MTE, create_sym_tensor_from_ptr

_ELEM_SIZE = {
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.uint8: 1,
}

# Caller-owned descriptor backing is pinned from successful buffer-backed init
# until successful collective finalize.  A failed finalize keeps this latch set
# so Python teardown cannot invalidate handles still referenced by ACLSHMEM.
_SHMEM_BACKING_LOCKED = False


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment``."""
    return (value + alignment - 1) // alignment * alignment


def _lcm(a: int, b: int) -> int:
    """Least common multiple of two positive integers."""
    return a // math.gcd(a, b) * b


def _chunk_nbytes(chunk_shape, dtype: torch.dtype) -> int:
    nbytes = _numel(chunk_shape) * _ELEM_SIZE[dtype]
    assert nbytes > 0, "chunk must have at least one element"
    return nbytes


def shmem_finalize() -> int:
    """Finalize the shmem symmetric heap and return the native status code.

    A non-zero return means native teardown did not complete.  Callers must
    retain every registered VMM allocation/handle and treat the process as
    still initialized; freeing caller-owned backing after such a failure is a
    use-after-free hazard for ACLSHMEM.
    """
    global _SHMEM_BACKING_LOCKED
    rc = int(acl_shmem_finalize())
    if rc == 0:
        _SHMEM_BACKING_LOCKED = False
    return rc


def shmem_init_with_ip_port(
    my_pe: int,
    n_pes: int,
    ip_port: str,
    descriptors,
    tail_bytes: int = 0,
    data_op_engine_type: int = ACLSHMEM_DATA_OP_MTE,
    device_id: int | None = None,
    enable_udma: bool | None = None,
    qp_count: int = 0,
    prefetch_overlap: bool = False,
) -> None:
    """ip_port/DEFAULT bootstrap 的 buffer-backed shmem 对称堆初始化（collective）。

    等价 shmem Python 包的 ``aclshmem_init(InitAttr(ip_port=...))``，但走
    buffer-backed（``aclshmemx_init_attr_with_buffers``，descriptor 定义见
    ``shmem_init_with_buffer``）。这是**多机**（多节点）的运行方式：全体 rank 传
    同一个 ``ip_port``（``"tcp://<rank0_ip>:<port>"`` 或 ``"tcp6://[ipv6]:<port>"``），
    rank0（my_pe=0）建 config store server、其余 rank 连 client，不依赖 dist 广播
    UID —— 对称空间可跨节点。``tail_bytes`` 非零时 shmem 保留一段自家 malloc 堆。

    ``my_pe`` / ``n_pes`` 必须与 ``aclshmem_my_pe()`` / ``aclshmem_n_pes()`` 一致
    （调用方从 dist 取 rank/world_size 即可）。
    """
    global _SHMEM_BACKING_LOCKED
    if device_id is None:
        device_id = int(torch.npu.current_device())
    # Match the UID-backed path's ownership transaction: seal the registry
    # before descriptor conversion/native collectives and roll the seal back
    # only when initialization did not succeed.
    was_locked = _SHMEM_BACKING_LOCKED
    _SHMEM_BACKING_LOCKED = True
    try:
        native_descriptors = [
            (int(addr), int(size), int(mh), fb if isinstance(fb, bytes) else bytes(fb or b""))
            for (addr, size, mh, fb) in descriptors
        ]
        rc = acl_shmem_init_with_buffers_ip_port(
            int(my_pe),
            int(n_pes),
            int(tail_bytes),
            int(data_op_engine_type),
            ip_port,
            native_descriptors,
            int(device_id),
            bool(enable_udma),
            int(qp_count),
            **({"prefetch_overlap": True} if prefetch_overlap else {}),
        )
    except Exception:
        if not was_locked:
            _SHMEM_BACKING_LOCKED = False
        raise
    if rc != 0:
        if not was_locked:
            _SHMEM_BACKING_LOCKED = False
        raise RuntimeError(f"acl_shmem_init_with_buffers_ip_port failed with {rc}")


class VmmAllocation:
    """Keep a physical allocation and its Fabric V2 handle alive for SHMEM."""

    def __init__(self, source_va, mem_handle, size, fabric_handle_bytes):
        self.source_va = int(source_va)
        self.mem_handle = mem_handle
        # SHMEM 初始化直接使用传入的 64 字节 Fabric V2 句柄。
        self.fabric_handle_bytes = bytes(fabric_handle_bytes or b"")
        self.size = int(size)
        self._destroyed = False
        self._registered = False

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._registered and _SHMEM_BACKING_LOCKED:
            raise RuntimeError("cannot release VMM descriptor backing before a successful collective shmem finalize")
        acl_vmm_free_source(self.source_va, self.mem_handle)
        self._destroyed = True


_VMM_REGISTRY: list[VmmAllocation] = []

# ``create_sym_tensor_from_source`` 的结果缓存，键见该函数。值里同时存了
# allocation 引用，命中时用它做一次 ``_destroyed`` 存活检查 —— 这样既省掉
# 线性扫描 + 两次 C++ 调用，又不会把已销毁 allocation 的悬垂 view 交出去。
_SYM_TENSOR_CACHE: dict = {}


def register_symmetric_descriptor(allocation: VmmAllocation) -> None:
    """登记一个 VMM 区间，供框架收集进 buffer-backed 对称空间初始化。"""
    if _SHMEM_BACKING_LOCKED:
        raise RuntimeError(
            "cannot register a symmetric descriptor after buffer-backed "
            "shmem initialization; it would not belong to the active heap"
        )
    _VMM_REGISTRY.append(allocation)
    allocation._registered = True


def symmetric_descriptors():
    """返回所有**未销毁** VMM 区间的 ``(addr, size, mem_handle, fabric_bytes)``。

    与 ``acl_shmem_init_with_buffers`` 的 descriptor 格式一致：mem_handle 传 0 且
    fabric_bytes 为空表示 VA-only（shmem 从 addr 保留分配句柄）；fabric_bytes 非空
    时 shmem 直接用它（不再 re-export）。已 ``destroy()`` 的分配会被跳过。
    """
    return tuple(
        (a.source_va, a.size, int(a.mem_handle) if a.mem_handle else 0, a.fabric_handle_bytes)
        for a in _VMM_REGISTRY
        if not getattr(a, "_destroyed", False)
    )


def create_vmm_physical(shape, dtype: torch.dtype, device: int) -> torch.Tensor:
    """Register a granularity-aligned VMM allocation and view its requested shape."""
    nbytes = _chunk_nbytes(shape, dtype)
    device_id = int(device)
    gran = int(acl_vmm_granularity(device_id))
    alloc_size = ((nbytes + gran - 1) // gran) * gran
    va, handle, _, size, fabric_bytes = acl_vmm_alloc_source(alloc_size, device_id)
    allocation = VmmAllocation(va, handle, size, fabric_bytes)
    try:
        tensor = create_sym_tensor_from_ptr(va, list(shape), dtype, torch.device(f"npu:{device_id}"))
        tensor._vmm_allocation = allocation
        register_symmetric_descriptor(allocation)
    except Exception:
        # Registration can fail when the active heap has already frozen its
        # descriptor set.  This allocation was never registered/referenced by
        # SHMEM, so release its source mapping/handle transactionally.
        allocation.destroy()
        raise
    return tensor


def map_to_sym_ptr(va, name: str) -> int:
    """把已注册的本地 VA 翻译成本地 shmem 对称地址（``get_buffer_ptr``）。

    要求 buffer-backed 对称堆已初始化（``shmem_init_with_buffer``）且 ``va`` 已登记。
    未注册/未初始化时报错。
    """
    sym = int(acl_shmem_get_buffer_ptr(int(va)))
    if sym == 0:
        raise RuntimeError(
            f"{name}: VA 0x{int(va):x} is not registered in the buffer-backed "
            f"shmem heap; call shmem_init_with_buffer with its descriptor first"
        )
    return sym


# Prefetch resolves the local Home and Slot source addresses through SHMEM.
_OWNER_SOURCE_VA_ATTR = "_moonep_owner_source_va"
_SLOT_SOURCE_VA_ATTR = "_moonep_slot_source_va"


def attach_local_source_addresses(tensor, owner_source_va, slot_source_va):
    """把本 rank 本地 home/slot chunk 的 source VA 附加到 full weight 张量上。

    供框架/测试在构造 full weight 后调用；Buffer 的 prefetch VMM
    路径据此用 ``get_buffer_ptr`` 构造本地 shmem 张量。
    """
    setattr(tensor, _OWNER_SOURCE_VA_ATTR, int(owner_source_va))
    setattr(tensor, _SLOT_SOURCE_VA_ATTR, int(slot_source_va))
    return tensor


def create_sym_tensor_from_source(
    source_va, shape, dtype: torch.dtype, device, name: str, *, allow_logical_extent: bool = False
) -> torch.Tensor:
    """从已登记的本地 source VA 构造本地 shmem 张量（get_buffer_ptr 翻译）。

    ``source_va`` 必须精确对应一个已登记且未销毁的 VMM allocation。默认请求
    view 不能大于该 allocation 的物理字节数；否则非 owning tensor metadata 会把
    kernel 可访问范围伪装得比 caller-owned backing 更大，并在异步 MTE 中越界。

    ``allow_logical_extent`` 仅用于 prefetch home 的既有 ABI：它以逻辑 ``E``
    推导 ``epn=E/R``，但 kernel 实际只访问本地 ``epn`` 行。
    返回的张量 ``data_ptr()`` 即本地对称基址（统一对称槽位的本地部分）。

    **结果按 ``(source_va, shape, dtype, device, allow_logical_extent)`` 缓存。**
    prefetch 路径每层要构造 4 个（2 个 projection × home/slots），而 source VA
    在整轮推理里不变 —— 原先每次都要做一遍「线性扫 ``_VMM_REGISTRY`` +
    ``acl_shmem_get_buffer_ptr``（C++）+ 构造 storage」，实测约 85 us/次。
    命中时只多一次 dict 查找和一次 ``_destroyed`` 属性检查，不做线性扫描。
    """
    key = (int(source_va), tuple(int(d) for d in shape), dtype, str(device), bool(allow_logical_extent))
    hit = _SYM_TENSOR_CACHE.get(key)
    if hit is not None:
        cached_alloc, cached_tensor = hit
        # 存活检查：allocation 被 destroy 之后缓存的 view 就是悬垂指针
        if not getattr(cached_alloc, "_destroyed", False):
            return cached_tensor
        del _SYM_TENSOR_CACHE[key]

    source_va = int(source_va)
    allocation = next(
        (item for item in _VMM_REGISTRY if not getattr(item, "_destroyed", False) and int(item.source_va) == source_va),
        None,
    )
    if allocation is None:
        raise RuntimeError(f"{name}: source VA 0x{source_va:x} does not identify an active registered VMM allocation")
    requested_bytes = _chunk_nbytes(shape, dtype)
    if requested_bytes > int(allocation.size) and not allow_logical_extent:
        raise RuntimeError(
            f"{name}: requested symmetric view requires {requested_bytes} bytes, "
            f"but source allocation 0x{source_va:x} owns only "
            f"{int(allocation.size)} bytes"
        )
    sym = map_to_sym_ptr(source_va, name)
    tensor = create_sym_tensor_from_ptr(sym, shape, dtype, device)
    _SYM_TENSOR_CACHE[key] = (allocation, tensor)
    return tensor


class VmmProjection:
    """Own the virtual mappings for Home and Slot weights, without owning their physical storage."""

    def __init__(self, base, segments):
        self.base = int(base)
        self._segments = list(segments)  # (va, size, handle)
        self._destroyed = False

    def destroy(self) -> None:
        if self._destroyed:
            return
        for va, _, _ in self._segments:
            acl_vmm_unmap(va)
        if self.base:
            acl_vmm_release(self.base)
            self.base = 0
        self._destroyed = True


def create_full_projection_tensor(home, slot, E, B, rank, device):
    """构造 ``[E+B, H, H']`` VMM 投影视图（替代 ``torch.empty``）。

    ``home`` / ``slot`` 必须是已登记的 VMM chunk（``create_vmm_physical``），各自的
    ``_vmm_allocation`` 提供 gran 对齐的物理段。映射：
      - ``epn*row % gran == 0`` 时保持"全局专家行"布局：home 段 → 逻辑全局专家行
        ``[rank*epn, (rank+1)*epn)``（``aclrtMapMem`` 要求映射 VA 按 gran 对齐，
        ``epn*row`` 为 gran 倍数即保证所有 rank 的 ``rank*epn*row`` 都对齐）；
      - 否则回退布局：home 段从投影基址起（``[0, epn*row)``），slot 段放在
        ``ALIGN_UP(epn*row, lcm(gran, row))`` 起——``lcm(gran, row)`` 同时满足
        aclrtMapMem 的 gran 对齐与张量行边界（``row``）对齐，``slot_start`` 才能
        精确等于 ``slot_off // row``（否则 slot_off 落在行中间，别名断裂）。若
        ``slot_start > E``（等价 ``lcm(gran,row)/row > E``），该配置无法表示为
        ``[E+B]`` 行对齐投影，抛 ValueError。
    slot 段在"全局"布局下从 ``ALIGN_UP(E*row, gran)`` 起（``E*row`` 为 gran 倍数
    时即逻辑 ``[E, E+B)`` 行）。保留 VA 只覆盖实际映射的两个段，其余行是保留未映射
    区——kernel 不读投影视图（远端行走对称寻址）。

    返回张量 ``data_ptr()`` 即投影 VA 基址；该基址**未登记**进 buffer-backed shmem
    init，不能 ``map_to_sym_ptr``。``tensor._projection`` 持有可销毁句柄
    （``home_start`` / ``slot_start`` 给出 home/slot 段在 ``[E+B]`` 逻辑行号，
    供测试校验别名）。同一物理 handle 被映射进两个 VA（source_va 与投影基址），
    物理内存仍归 home/slot 的 ``_vmm_allocation``。
    """
    H, Hp = int(home.shape[1]), int(home.shape[2])
    row = H * Hp * int(home.element_size())
    gran = int(acl_vmm_granularity(int(device)))
    epn = int(home.shape[0])
    home_alloc = getattr(home, "_vmm_allocation", None)
    slot_alloc = getattr(slot, "_vmm_allocation", None)
    if home_alloc is None or slot_alloc is None:
        raise ValueError("home/slot must be VMM chunks (create_vmm_physical)")
    home_size = int(home_alloc.size)
    slot_size = int(slot_alloc.size)
    step = _lcm(gran, row)
    if (epn * row) % gran == 0:
        # 全局专家行布局（原语义；``aclrtMapMem`` 要求映射 VA 按 gran 对齐，
        # ``epn*row`` 为 gran 倍数即保证所有 rank 的 ``rank*epn*row`` 都对齐）。
        home_off = int(rank) * epn * row
        slot_off = _align_up(E * row, gran)
    else:
        # 回退布局：home 从投影基址起、slot 段放在 lcm(gran, row) 对齐的偏移
        # （同时满足 aclrtMapMem 的 gran 对齐与张量行边界对齐，slot_start 才
        # 精确等于 slot_off // row；否则 slot_off 落在行中间，别名断裂）。
        home_off = 0
        slot_off = _align_up(epn * row, step)
    home_start = home_off // row
    slot_start = slot_off // row
    if slot_start + B > E + B:
        raise ValueError(
            f"config not representable as a [E+B] row-aligned projection: "
            f"lcm(gran,row)/row = {step // row} forces slot_start={slot_start} "
            f"> E={E}; choose H*Hp so that lcm(2MiB, H*Hp*elemsize) <= E*row"
        )
    # 保留 VA 只覆盖实际映射的两个段（``ALIGN_UP(a)+ALIGN_UP(b)`` 可能超过
    # ``ALIGN_UP((E+B)*row)``，不能用逻辑总大小估算）。
    total = _align_up(max(home_off + home_size, slot_off + slot_size), gran)
    base = int(acl_vmm_reserve(total))
    segments = []
    try:
        for alloc, off in ((home_alloc, home_off), (slot_alloc, slot_off)):
            va = base + off
            acl_vmm_map(va, int(alloc.size), alloc.mem_handle, 0)
            acl_vmm_set_access(va, int(alloc.size), int(device))
            segments.append((va, int(alloc.size), alloc.mem_handle))
    except Exception:
        for va, _, _ in segments:
            with suppress(Exception):
                acl_vmm_unmap(va)
        with suppress(Exception):
            acl_vmm_release(base)
        raise
    tensor = create_sym_tensor_from_ptr(base, [E + B, H, Hp], home.dtype, torch.device(f"npu:{int(device)}"))
    proj = VmmProjection(base, segments)
    proj.home_start = home_start
    proj.slot_start = slot_start
    tensor._projection = proj
    return tensor


def shmem_init_with_buffer(
    descriptors,
    my_pe: int,
    n_pes: int,
    uid_bytes,
    tail_bytes: int = 0,
    data_op_engine_type: int = ACLSHMEM_DATA_OP_MTE,
    device_id: int | None = None,
    enable_udma: bool | None = None,
    qp_count: int = 0,
    prefetch_overlap: bool = False,
) -> None:
    """用 caller 映射的 VMM buffer 初始化 buffer-backed shmem 对称堆（collective）。

    ``descriptors`` = ``(addr, size, mem_handle, fabric_handle)`` 列表，每项对应一个
    已登记 VMM buffer（见 ``symmetric_descriptors()``）。所有 rank 传相同的
    descriptor 数量/大小。``uid_bytes`` 是 rank0 的 ``acl_shmem_get_unique_id()``
    经 dist 广播后的 UID。``tail_bytes`` 非零时 shmem 会保留一段自家 malloc 堆
    （``aclshmem_malloc`` 可用）。
    """
    global _SHMEM_BACKING_LOCKED
    if device_id is None:
        device_id = int(torch.npu.current_device())
    # Freeze the registry before taking/converting the descriptor snapshot and
    # entering the collective.  Otherwise a second Python thread could append
    # an allocation after the snapshot but before native init returns.
    was_locked = _SHMEM_BACKING_LOCKED
    _SHMEM_BACKING_LOCKED = True
    try:
        native_descriptors = [
            (int(addr), int(size), int(mh), fb if isinstance(fb, bytes) else bytes(fb or b""))
            for (addr, size, mh, fb) in descriptors
        ]
        rc = acl_shmem_init_with_buffers(
            int(my_pe),
            int(n_pes),
            int(tail_bytes),
            int(data_op_engine_type),
            uid_bytes,
            native_descriptors,
            int(device_id),
            bool(enable_udma),
            int(qp_count),
            **({"prefetch_overlap": True} if prefetch_overlap else {}),
        )
    except Exception:
        if not was_locked:
            _SHMEM_BACKING_LOCKED = False
        raise
    if rc != 0:
        if not was_locked:
            _SHMEM_BACKING_LOCKED = False
        raise RuntimeError(f"acl_shmem_init_with_buffers failed with {rc}")
