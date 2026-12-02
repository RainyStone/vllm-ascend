"""MoonEP Buffer API for planning, dispatch, prefetch, and combine over SHMEM."""

import logging
import os
import warnings
import weakref
from collections.abc import Sequence

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist

from ._common import (
    BARRIER_SLOTS,
    cross_rank_barrier,
)
from .buffer_c import (
    _OWNER_SOURCE_VA_ATTR,
    _SLOT_SOURCE_VA_ATTR,
    create_sym_tensor_from_ptr,
    create_sym_tensor_from_source,
    create_vmm_physical,
    map_to_sym_ptr,
)
from .planning import MoonEPCommPlan, allocate_planning_outputs, run_dispatch_planning

from .ops import (
    CombineOp,
    DispatchOp,
    PlanningOp,
    PrefetchOp,
)
from .launchers import planning_capabilities, planning_workspace_sizes
from .shmem_runtime import ShmemRuntime

logger = logging.getLogger(__name__)

_COMBINE_SYNC_BYTES_PER_RANK = 16 * 2 * 512

def _is_ascend950(device: int, props) -> bool:
    names = [os.environ.get("SOC_VERSION", ""), os.environ.get("ASCEND_SOC_VERSION", ""),
             getattr(props, "name", ""), getattr(props, "soc_name", "")]
    get_device_name = getattr(torch.npu, "get_device_name", None)
    if get_device_name is not None:
        try:
            names.append(get_device_name(device))
        except TypeError:
            try:
                names.append(get_device_name())
            except Exception:
                pass
        except Exception:
            pass
    return any("ascend950" in "".join(c for c in str(name).lower() if c.isalnum()) for name in names)


def _planning_num_sms(default: int, routes: int) -> int:
    """Block count for the planning kernel alone.

    Planning is almost pure fixed cost: one cross-rank ``barrier_all_vec`` plus
    14 grid-wide ``SyncAll<true>``, and a grid sync gets dearer with every extra
    block. Measured on 4 ranks, all 4 arriving together (isolated bench, NPU
    events, host latency excluded):

        routes (S*K)     128    512   2048   8192  32768  65536
        8 blocks        48.7   52.6   54.3   61.1  111.5  188.3  us
        32 blocks       58.3   60.5   61.6   63.7   71.7   85.8  us
        56 blocks       67.1   72.5   72.4   74.4      -      -  us

    So the narrow grid wins everywhere the engine actually runs decode
    (64 tokens/rank -> 512 routes) and small prefill, by ~8 us/call, and loses
    once the route count is large enough for the per-route stages to matter.
    Dispatch / combine / prefetch deliberately keep the full ``num_sms``: they
    are bandwidth-bound (prefetch measured 96% MTE2-busy) and want every block.

    ``MOONEP_PLANNING_NUM_SMS`` overrides the choice outright.
    """
    raw = os.environ.get("MOONEP_PLANNING_NUM_SMS")
    if raw:
        value = int(raw)
    elif routes <= 8192:
        value = 8
    else:
        value = max(8, min(default, 32))
    if not 8 <= value <= 56:
        raise ValueError(
            f"planning block dim must be in [8, 56], got {value} "
            "(the planning kernel validates core_num)")
    return value


def _op_ws_bytes_from_env() -> int:
    """Dispatch and combine use their sync buffers. Reserve extra workspace only on explicit request."""
    return int(os.environ.get("MOONEP_ASCEND_OP_WS_BYTES") or 0)


def _log_context_buffer_size(ctx: dict) -> None:
    def tensor_nbytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def format_nbytes(nbytes: int) -> str:
        if nbytes >= 1 << 30:
            return f"{nbytes / (1 << 30):.2f} GiB"
        if nbytes >= 1 << 20:
            return f"{nbytes / (1 << 20):.2f} MiB"
        if nbytes >= 1 << 10:
            return f"{nbytes / (1 << 10):.2f} KiB"
        return f"{nbytes} B"

    if int(ctx['rank']) != 0:
        return

    R = int(ctx['R'])
    hidden_chunk_bytes = tensor_nbytes(ctx['hidden_buf'])
    meta_vars_bytes = sum(tensor_nbytes(ctx[name]) for name in (
        'weights_buf',
        'barrier_buf',
        'combine_sync_buffer',
        'dispatch_sync_buffer',
    ))
    local_temp_bytes = tensor_nbytes(ctx['planning_workspace'])
    op_workspace_bytes = sum(op._ws_bytes for op in ctx['kernels'].values())
    combine_udma_payload_bytes = (
        int(ctx['NvS']) * int(ctx['H']) * torch.bfloat16.itemsize
        + int(ctx['R']) * int(ctx['NvS']) * torch.float32.itemsize
    )
    combine_udma_local_workspace_bytes = (
        (combine_udma_payload_bytes + 63) // 64 * 64
        + 32 * 64
    )

    log_lines = [
        "MoonEP-Ascend comm buffer sizes (per rank):",
        "  config                 : "
        f"R={ctx['R']}, S={ctx['S']}, H={ctx['H']}, E={ctx['E']}, "
        f"K={ctx['K']}, NvS={ctx['NvS']}",
        "  sm_count               : "
        f"num_sms={ctx['num_sms']}, "
        f"planning_num_sms={ctx.get('planning_num_sms', ctx['num_sms'])}",
        f"  hidden_chunk           : {format_nbytes(hidden_chunk_bytes)}",
        f"  meta_vars              : {format_nbytes(meta_vars_bytes)}",
        f"  local_temp             : {format_nbytes(local_temp_bytes)}",
        f"  op_symmetric_workspace : {format_nbytes(op_workspace_bytes)}",
        f"  combine_udma_ws (lazy) : "
        f"{format_nbytes(combine_udma_local_workspace_bytes)}",
        f"  total_shmem+local      : "
        f"{format_nbytes(hidden_chunk_bytes + meta_vars_bytes + local_temp_bytes + op_workspace_bytes + combine_udma_local_workspace_bytes)}",
    ]
    logger.info("\n".join(log_lines))


def _create_context(
    S: int,
    H: int,
    K: int,
    E: int,
    num_ep_ranks: int,
    num_sms: int | None = None,
    token_padding: int = 128,
    B: int | None = None,
    group: "dist.ProcessGroup | None" = None,
    rank: int | None = None,
    use_udma: bool = True,
    udma_flags: dict | None = None,
) -> dict:
    """Pre-allocate all shmem symmetric chunks and local temp buffers.

    Ascend applies no token/expert padding and no per-allocation 2 MiB padding:
    ``NvS`` is exactly ``S*K``. Planning owns one exact-size symmetric workspace
    for device communication and the context owns one contiguous local int32
    workspace whose aligned subregions are derived by the C++ launcher.
    There is no cross-rank contiguous VA: remote chunk access goes through the
    peer symmetric address (host put/get, or device aclshmem_ptr in kernels).
    """
    if num_sms is None:
        num_sms = 32
    assert isinstance(num_sms, int) and num_sms > 0, \
        f"num_sms must be a positive int, got {num_sms}"
    R = num_ep_ranks
    uses_process_group = rank is None
    if uses_process_group:
        rank = dist.get_rank(group=group)
        assert R == dist.get_world_size(group=group), (
            f"num_ep_ranks ({R}) must equal group world size "
            f"({dist.get_world_size(group=group)})"
        )
    else:
        assert group is None, "group must be None when rank is provided explicitly"
        assert isinstance(rank, int) and 0 <= rank < R, (
            f"rank must be an int in [0, {R}), got {rank}"
        )
    N = S * K
    device = torch.npu.current_device()
    dev = f"npu:{device}"
    props = torch.npu.get_device_properties(device)
    udma_supported = _is_ascend950(device, props)

    epn = E // R
    assert E % R == 0, f"E ({E}) must be divisible by R ({R})"
    assert isinstance(token_padding, int) and token_padding > 0, \
        f"token_padding must be a positive int, got {token_padding}"
    if B is None:
        B = epn
    assert isinstance(B, int) and B > 0, f"B must be a positive int, got {B}"

    # Ascend: no token-padding / expert-alignment padding and no 2 MiB-aligned
    # padding. shmem cross-rank transfer needs no padding to a fixed length, and
    # individual symmetric allocations need no 2 MiB alignment (only the per-PE
    # heap ``mem_size`` must be 2 MiB-aligned). The logical NvS is exactly the
    # route count S*K, and the hidden chunk is allocated at that exact shape.
    NvS = S * K

    # Planning int32 range guard (there is no cross-rank contiguous VA).
    int32_max = 2**31 - 1
    assert 0 < N < int32_max, (
        "planning requires 0 < S*K < int32_max: "
        f"S={S}, K={K}, S*K={N}, int32_max={int32_max}"
    )
    # The planning workspace layout is derived from the planning block dim, so
    # this must resolve before the sizing call and be reused by PlanningOp.
    planning_num_sms = _planning_num_sms(num_sms, N)
    planning_local_elems, planning_symmetric_bytes = planning_workspace_sizes(
        S, K, E, NvS, R, planning_num_sms
    )
    writes_local_counts, skips_source_dup = planning_capabilities()
    # ================================================================
    # Allocate communication chunks as CANN VMM physical chunks (collective).
    # 仅 buffer-backed 路径：shmem 未初始化时构造 Buffer，通信 chunk 是 CANN VMM
    # （source VA），登记进全局 descriptor 注册表；调用方构造完所有 Buffer 后做
    # ShmemRuntime.init_with_buffer，Buffer._ensure_shmem_views 再把 chunk 翻译成
    # 内核要的对称地址（不是 source VA）。
    # ================================================================
    hidden_buf, _, _ = create_vmm_physical([NvS, H], torch.bfloat16, device)
    # Cross-rank (symmetric) dispatch metadata.
    weights_buf, _, _ = create_vmm_physical([NvS], torch.int32, device)
    barrier_buf, _, _ = create_vmm_physical(
        [BARRIER_SLOTS], torch.int32, device)
    vmm_chunks = {
        'hidden_buf': hidden_buf._vmm_allocation,
        'weights_buf': weights_buf._vmm_allocation,
        'barrier_buf': barrier_buf._vmm_allocation,
    }

    # Combine owns a separate grant/done cacheline pool.  Keeping this distinct
    # from dispatch prevents the two protocols from sharing flag generations or
    # becoming coupled through their unrelated layouts.
    combine_sync_buffer, _, _ = create_vmm_physical(
        [R * _COMBINE_SYNC_BYTES_PER_RANK], torch.uint8, device)
    combine_sync_buffer.zero_()
    vmm_chunks['combine_sync_buffer'] = combine_sync_buffer._vmm_allocation

    # Dispatch sync_buffer：Token 控制区后追加 16 个 Token AIV 的四轮本地同步区。
    dispatch_sync_buffer, _, _ = create_vmm_physical(
        [R * 16 * 6 * 512 + 16 * 4 * 512], torch.uint8, device)
    dispatch_sync_buffer.zero_()
    vmm_chunks['dispatch_sync_buffer'] = dispatch_sync_buffer._vmm_allocation
    # Zero this rank's barrier words (writes through to the VMM source VA).
    barrier_buf.zero_()

    planning_workspace = torch.empty(
        planning_local_elems, dtype=torch.int32, device=dev
    )

    # ================================================================
    # Kernel ops (ascend_deepep-style: created at Buffer init)
    # ================================================================
    ws = _op_ws_bytes_from_env()
    kernels = {
        'planning': PlanningOp(ws_bytes=planning_symmetric_bytes,
                               num_sms=planning_num_sms),
        'dispatch': DispatchOp(ws_bytes=ws, num_sms=num_sms),
        'combine': CombineOp(ws_bytes=ws, num_sms=num_sms),
        'prefetch': PrefetchOp(ws_bytes=0, num_sms=num_sms),
    }
    ctx_udma_flags = {'planning': False, 'dispatch': True, 'combine': True,
                      'prefetch': True}
    requested_udma = {name: bool(use_udma) for name in ctx_udma_flags}
    if udma_flags:
        requested_udma.update({name: bool(value) for name, value in udma_flags.items()})
    effective_udma = {name: bool(udma_supported and ctx_udma_flags[name] and requested_udma[name])
                      for name in ctx_udma_flags}
    os.environ['ASCEND_MOONEP_USE_UDMA'] = '1' if any(effective_udma.values()) else '0'
    for name, enabled in effective_udma.items():
        os.environ[f'ASCEND_MOONEP_{name.upper()}_USE_UDMA'] = '1' if enabled else '0'

    ctx = {
        'rank': rank,
        'group': group,
        '_uses_process_group': uses_process_group,
        'R': R, 'E': E, 'S': S, 'K': K, 'H': H,
        'B': B,
        'N': N, 'NvS': NvS,
        'num_sms': num_sms,
        'planning_num_sms': planning_num_sms,
        'planning_writes_local_counts': writes_local_counts,
        'planning_skips_source_dup': skips_source_dup,
        'device': device,
        '_udma_supported': udma_supported,
        '_udma_ctx_flags': ctx_udma_flags,
        '_udma_user_flags': requested_udma,
        '_planning_use_udma': effective_udma['planning'],
        '_dispatch_use_udma': effective_udma['dispatch'],
        '_combine_use_udma': effective_udma['combine'],
        '_prefetch_use_udma': effective_udma['prefetch'],
        # shmem symmetric chunks (tensors; tensor.data_ptr() is the symmetric
        # base for peer addressing / device RMA — no separate Buffer handles).
        'hidden_buf': hidden_buf,
        'weights_buf': weights_buf,
        'barrier_buf': barrier_buf,
        'combine_sync_buffer': combine_sync_buffer,
        'dispatch_sync_buffer': dispatch_sync_buffer,
        'shmem_chunks': [
            hidden_buf,
            weights_buf,
            barrier_buf,
            combine_sync_buffer,
            dispatch_sync_buffer,
        ],
        # CANN VMM 分配（source_va + mem_handle + shareable_va）：框架收集进
        # buffer-backed shmem init（ShmemRuntime.init_with_buffer）、Buffer
        # destroy 走 VMM 逆操作。
        'vmm_chunks': vmm_chunks,
        # One local allocation; C++ slices every 32-byte-aligned subregion.
        'planning_workspace': planning_workspace,
        # Local views (rebuilt over translated shmem addresses once
        # _ensure_shmem_views runs after init_with_buffer).
        'hidden_buf_local': hidden_buf[:NvS],
        'weights_buf_local': weights_buf[:NvS],
        # Kernel ops + barrier state
        'kernels': kernels,
        '_barrier_round': 0,
        # buffer-backed 路径：等 init_with_buffer 后由 _ensure_shmem_views 翻译。
        '_shmem_views_ready': False,
        # 注册进 buffer-backed init 的 VA 区间总字节（各 VMM chunk / op workspace 按
        # 2MiB 粒度对齐后的实际分配大小）—— 供框架预算 descriptor 大小。
        'shmem_footprint_bytes': (
            sum(a.size for a in vmm_chunks.values())
            + sum(
                int(op._ws_tensor._vmm_allocation.size)
                if op._ws_tensor is not None
                and getattr(op._ws_tensor, '_vmm_allocation', None) is not None
                else 0
                for op in kernels.values()
            )
        ),
    }
    _log_context_buffer_size(ctx)
    return ctx


def _validate_weighted_combine_inputs(
    ctx, plan, hidden_nvsh, source_topk_weights_sk, *, num_tokens, fused_publish, zero_copy, row_counts,
) -> tuple[int, int, int]:
    """Validate the input layout and return capacity, hidden size, and valid token count."""
    capacity = int(ctx["S"])
    hidden_size = int(ctx["H"])
    top_k = int(ctx["K"])
    valid_tokens = int(num_tokens)
    if not 1 <= valid_tokens <= capacity:
        raise ValueError("weighted combine requires explicit real tokens in [1,S]")
    if not isinstance(plan, MoonEPCommPlan):
        raise TypeError("plan must be a MoonEPCommPlan")
    if (plan.N, plan.R, plan.K) != (capacity * top_k, int(ctx["R"]), top_k):
        raise ValueError("weighted plan geometry does not match Buffer")
    weight_stride = ((top_k + 7) // 8) * 8
    if (
        hidden_nvsh.dtype != torch.bfloat16
        or hidden_nvsh.ndim != 2
        or hidden_nvsh.shape[1] != hidden_size
        or not hidden_nvsh.is_contiguous()
    ):
        raise ValueError("hidden_nvsh must be contiguous BF16 [rows,H]")
    if fused_publish:
        if zero_copy:
            raise ValueError("fused_publish and zero_copy are mutually exclusive")
        if hidden_nvsh.shape[0] > capacity * top_k:
            raise ValueError("Fused publish source exceeds Buffer capacity")
    elif tuple(hidden_nvsh.shape) != (capacity * top_k, hidden_size):
        raise ValueError("Legacy weighted combine requires [S*K,H]")
    elif row_counts is not None:
        raise ValueError("row_counts requires fused_publish=True")
    if (
        source_topk_weights_sk.dtype != torch.float32
        or tuple(source_topk_weights_sk.shape) != (capacity, weight_stride)
        or not source_topk_weights_sk.is_contiguous()
    ):
        raise ValueError("source_topk_weights_sk must be contiguous FP32 [S,align8(K)]")
    if source_topk_weights_sk.device != hidden_nvsh.device:
        raise ValueError("weighted combine inputs must be on the same device")
    return capacity, hidden_size, valid_tokens


class Buffer:
    """Ascend MoonEP communication buffer owner (仅 buffer-backed 路径).

    A Buffer owns the communication chunks, local scratch tensors, the kernel
    op objects (created at init), and the async communication stream.

    仅 buffer-backed（见 analysis doc §4）：通信 chunk 是 CANN VMM（source VA +
    shareable VA），构造时登记进全局 descriptor 注册表；调用方构造完所有 Buffer
    后做一次 ``ShmemRuntime.init_with_buffer``，Buffer 在首次
    dispatch/combine/prefetch 时经 ``_ensure_shmem_views`` 把 chunk
    翻译成内核要的对称地址。
    Call ``destroy()`` before tearing down the process group; the shmem runtime
    finalize 归框架/调用方（Buffer 不再自行 finalize）。
    """

    def __init__(
        self,
        S: int,
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        num_sms: int | None = None,
        token_padding: int = 128,
        B: int | None = None,
        group: "dist.ProcessGroup | None" = None,
        comm_stream_priority: int = -1,
        enable_pdl: bool = True,
        explicitly_destroy: bool = False,
        rank: int | None = None,
        **kwargs,
    ):
        """Allocate and hold all communication buffers.

        Args: same as ``moonep.api.Buffer``. ``token_padding`` is accepted for
        moonep API compatibility but ignored on Ascend (no token-padding in the
        NvS layout). ``enable_pdl`` is reserved on Ascend (CUDA programmatic
        dependent launch has no equivalent) and kept only for API compatibility.
        ``rank`` may be supplied by bootstrap paths that do not create a
        torch.distributed process group.
        """
        # 仅 buffer-backed：构造时 shmem 未初始化，通信 chunk 是 CANN VMM，登记进
        # 全局 descriptor 注册表，等框架/测试调 ShmemRuntime.init_with_buffer。
        # 真正需要 shmem 地址的调用点（dispatch/combine/prefetch）
        # 经 _ensure_shmem_views 校验并翻译。
        allowed_udma = {'planning', 'dispatch', 'combine', 'prefetch'}
        use_udma = kwargs.pop('use_udma', False)
        if not isinstance(use_udma, bool):
            raise TypeError('use_udma must be a bool')
        udma_flags = {}
        for name in allowed_udma:
            for key in (f'{name}_use_udma', f'use_udma_{name}'):
                if key in kwargs:
                    value = kwargs.pop(key)
                    if not isinstance(value, bool):
                        raise TypeError(f'{key} must be a bool')
                    udma_flags[name] = value
                    break
        if kwargs:
            raise TypeError(f'unexpected Buffer kwargs: {sorted(kwargs)}')
        self._shmem_ready = False
        assert isinstance(comm_stream_priority, int), (
            f"comm_stream_priority must be an int, got "
            f"{type(comm_stream_priority).__name__}"
        )
        assert isinstance(enable_pdl, bool), (
            f"enable_pdl must be a bool, got {type(enable_pdl).__name__}"
        )
        self.explicitly_destroy = explicitly_destroy
        self.comm_stream_priority = comm_stream_priority
        self.enable_pdl = enable_pdl
        self._comm_stream: torch_npu.npu.Stream | None = None
        self._destroyed = False
        self._ctx = _create_context(
            S, H, K, E, num_ep_ranks,
            num_sms=num_sms,
            token_padding=token_padding,
            B=B,
            group=group,
            rank=rank,
            use_udma=use_udma,
            udma_flags=udma_flags,
        )
        # buffer-backed 路径：等 init_with_buffer 后 _ensure_shmem_views 才置 True。
        self._shmem_ready = False
        self._comm_stream = torch_npu.npu.Stream(
            device=int(self._ctx['device']),
            priority=self.comm_stream_priority,
        )

    @classmethod
    def create_capacity_pool(cls, capacities: Sequence[int], H: int, K: int, E: int,
                             num_ep_ranks: int, **kwargs) -> dict[int, "Buffer"]:
        """Create capacity-specific Buffers backed by one symmetric allocation set.

        All ranks must select the same capacity and finish consuming one dispatch
        and combine before reusing the storage on another stream. The largest
        Buffer owns the storage. Destroying it invalidates every smaller view.
        """
        tiers = sorted(set(capacities))
        if not tiers or any(type(cap) is not int or cap <= 0 for cap in tiers):
            raise ValueError("capacity tiers must be positive integers")
        owner = cls(tiers[-1], H, K, E, num_ep_ranks, **kwargs)
        owner._capacity_views = weakref.WeakSet()
        return {cap: owner if cap == tiers[-1] else _CapacityView(owner, cap) for cap in tiers}

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def symmetric_footprint(self) -> int:
        """Registered symmetric VA bytes this Buffer consumes.

        Buffer 通信 chunk + RMA op workspace 的 CANN VMM 字节总数（即注册进
        buffer-backed shmem init 的 descriptor 大小）。框架侧的 full weight
        本地物理段在其外；框架按 §6 收集
        ``buffer_c.symmetric_descriptors()`` 统一做 init_with_buffer。
        """
        ctx = self._ctx
        assert ctx is not None, "Buffer is destroyed"
        return int(ctx['shmem_footprint_bytes'])

    def _require_ctx(self) -> dict:
        assert not self._destroyed, "MoonEP-Ascend Buffer has been destroyed"
        assert self._ctx is not None, "MoonEP-Ascend Buffer is not initialized"
        return self._ctx

    def _ensure_shmem_views(self) -> None:
        """Translate the VMM communication chunks to their kernel-facing shmem
        addresses once the buffer-backed shmem heap is initialized.

        After ``ShmemRuntime.init_with_buffer`` each registered source VA maps
        to a local shmem symmetric address (``map_to_sym_ptr``); the kernels
        address the chunks via that symmetric address (``aclshmem_ptr`` / device
        RMA), so the ctx chunk tensors are rebuilt over the translated pointers.
        Idempotent; raises if shmem is not yet buffer-backedly initialized.
        """
        ctx = self._require_ctx()
        if ctx.get('_shmem_views_ready'):
            return
        if not ShmemRuntime.is_initialized():
            raise RuntimeError(
                "MoonEP-Ascend Buffer requires the buffer-backed shmem heap "
                "(ShmemRuntime.init_with_buffer) before dispatch/combine/"
                "prefetch; construct all Buffers first, then call "
                "ShmemRuntime.init_with_buffer")
        for name in (
            'hidden_buf',
            'weights_buf',
            'barrier_buf',
            'combine_sync_buffer',
            'dispatch_sync_buffer',
        ):
            allocation = ctx['vmm_chunks'][name]
            sym = map_to_sym_ptr(allocation.source_va, name)
            src = ctx[name]
            ctx[name] = create_sym_tensor_from_ptr(
                sym, src.shape, src.dtype, src.device)
        ctx['hidden_buf_local'] = ctx['hidden_buf'][:ctx['NvS']]
        ctx['weights_buf_local'] = ctx['weights_buf'][:ctx['NvS']]
        ctx['_shmem_views_ready'] = True
        self._shmem_ready = True

    def destroy(self) -> None:
        """Synchronize and release all shmem symmetric resources.

        Collective: every rank must call ``destroy`` together. Must be called
        before tearing down the process group. Idempotent.

        调用顺序契约（R4）：**先 ``ShmemRuntime.finalize()`` 再本方法**。Buffer
        自身不 finalize shmem（归框架/调用方）；VMM 物理 handle 必须存活到
        ``aclshmem_finalize`` 完成（shmem_host_init.h），先 free 物理内存再
        finalize 是 use-after-free。见 kernel_test_utils.destroy_active_buffers。
        """
        if self._destroyed:
            return
        ctx = self._ctx
        if ctx is None:
            self._destroyed = True
            return

        if self._comm_stream is not None:
            self._comm_stream.synchronize()
        torch_npu.npu.synchronize()
        group = ctx.get('group')
        uses_process_group = bool(ctx.get('_uses_process_group', True))
        if uses_process_group and dist.is_initialized():
            dist.barrier(group=group)

        for view in tuple(getattr(self, "_capacity_views", ())):
            view.destroy()

        # Collective teardown: kernel ops first (their workspaces), then the
        # VMM communication chunks (unmap -> release -> free_physical), then a
        # trailing barrier so no rank frees memory another rank is still using.
        # shmem 总体 init/finalize 归框架/调用方（不再自行 shmem_finalize）。
        for op in ctx['kernels'].values():
            op.destroy()
        for name in (
            'hidden_buf',
            'weights_buf',
            'barrier_buf',
            'combine_sync_buffer',
            'dispatch_sync_buffer',
        ):
            allocation = ctx['vmm_chunks'].get(name)
            if allocation is not None:
                allocation.destroy()
        if uses_process_group:
            dist.barrier(group=group)

        # Drop views before owners. Tensor deleters must NOT release the shmem
        # allocations — release happened via core.free above.
        for key in (
            'hidden_buf_local',
            'weights_buf_local',
            'hidden_buf',
            'weights_buf',
            'barrier_buf',
            'combine_sync_buffer',
            'planning_workspace',
            'dispatch_sync_buffer',
        ):
            ctx.pop(key, None)
        ctx.clear()
        self._ctx = None
        self._comm_stream = None
        self._destroyed = True

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        if getattr(self, "explicitly_destroy", False):
            warnings.warn(
                "MoonEP-Ascend Buffer was not destroyed explicitly; resources may leak.",
                ResourceWarning,
            )
            return
        try:
            self.destroy()
        except Exception as exc:
            warnings.warn(
                f"MoonEP-Ascend Buffer destructor failed to destroy resources: {exc!r}",
                ResourceWarning,
            )

    def _run_dispatch_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None,
        planning_args,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        *,
        inter_rank_sync: bool,
        zero_copy: bool,
    ) -> None:
        if inter_rank_sync:
            cross_rank_barrier(ctx, None)

        if planning_args is not None:
            topk_flat, tokens_per_expert, cu_seqlens = planning_args
            run_dispatch_planning(ctx, topk_flat, tokens_per_expert, cu_seqlens, plan)

        ctx['kernels']['dispatch'].compute(
            ctx,
            hidden_sh,
            route_weights_sk,
            plan,
            build_dedup_map=planning_args is not None,
            shmem_instance_id=0,
        )
        if not zero_copy:
            # master-style boundary copies (same stream, plain device copies).
            hidden_nvsh.copy_(ctx['hidden_buf_local'])
            if route_weights_nvs is not None:
                route_weights_nvs.copy_(
                    ctx['weights_buf_local'].view(torch.float32)
                )

    def _run_combine_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        route_weights_sk: torch.Tensor | None,
        *,
        inter_rank_sync: bool,
        zero_copy: bool,
    ) -> None:
        if not zero_copy:
            # master-style boundary copies into the shard (same stream).
            ctx['hidden_buf_local'].copy_(hidden_nvsh)
            if route_weights_nvs is not None:
                ctx['weights_buf_local'].copy_(
                    route_weights_nvs.view(torch.int32)
                )
        # Publish the local shard before either implementation starts reading
        # peer shards.  Keeping this boundary common lets CombineOp own the
        # implementation selection without duplicating Buffer call paths.
        if inter_rank_sync:
            cross_rank_barrier(ctx, None)
        # Prologue is folded into moonEP_combine (cf. dispatch_epilogue).
        ctx['kernels']['combine'].compute(
            ctx,
            hidden_sh,
            plan,
            output_sk=route_weights_sk,
            shmem_instance_id=0,
        )

    def _run_prefetch_weight_on_current_stream(
        self,
        ctx: dict,
        experts_to_copy: torch.Tensor,
        weight_prefetch_args,
    ) -> None:
        """Resolve local Home/Slot addresses and prefetch this rank's selected experts."""
        self._ensure_shmem_views()
        # The kernel uses global E to find the owner of an expert. The Home
        # pointer, however, starts at this rank's first physical expert row.
        E = int(ctx['E'])
        experts_to_fetch = experts_to_copy[int(ctx['rank'])]
        B = int(ctx['B'])
        for full_weight in weight_prefetch_args:
            H = int(full_weight.shape[1])
            Hp = int(full_weight.shape[2])
            home_source_va = getattr(full_weight, _OWNER_SOURCE_VA_ATTR, None)
            slot_source_va = getattr(full_weight, _SLOT_SOURCE_VA_ATTR, None)
            if home_source_va is None or slot_source_va is None:
                raise RuntimeError(
                    "full_weight is missing _moonep_owner_source_va / "
                    "_moonep_slot_source_va: the framework must attach this "
                    "rank's local home/slot chunk source VAs (buffer_c."
                    "attach_local_source_vas) so the Buffer can translate them "
                    "via get_buffer_ptr")
            weight_home = create_sym_tensor_from_source(
                home_source_va, [E, H, Hp], torch.bfloat16, full_weight.device,
                'weight_home', allow_logical_extent=True)
            weight_slots = create_sym_tensor_from_source(
                slot_source_va, [B, H, Hp], torch.bfloat16, full_weight.device,
                'weight_slots')
            ctx['kernels']['prefetch'].compute(
                ctx,
                weight_home,
                weight_slots,
                experts_to_fetch,
                shmem_instance_id=0,
            )

    # ------------------------------------------------------------------
    # Public API (identical signatures to moonep.api.Buffer)
    # ------------------------------------------------------------------
    # -- optional per-call output reuse (dispatch(reuse_outputs=True)) --------
    def _reused_cache(self) -> dict:
        cache = getattr(self, "_output_cache", None)
        if cache is None:
            cache = self._output_cache = {}
        return cache

    def _reused_output(self, key, like_tensor=None, *, shape=None,
                       dtype=None, device=None):
        cache = self._reused_cache()
        tensor = cache.get(key)
        if tensor is None:
            tensor = (torch.empty_like(like_tensor) if like_tensor is not None
                      else torch.empty(shape, dtype=dtype, device=device))
            cache[key] = tensor
        return tensor

    def _reused_plan_outputs(self, ctx):
        cache = self._reused_cache()
        pair = cache.get("plan_outputs")
        if pair is None:
            pair = allocate_planning_outputs(ctx)
            cache["plan_outputs"] = pair
        return pair

    def dispatch_mxfp8(self, hidden_sh, route_weights_sk=None, topk_experts_sk=None,
                      tokens_per_expert=None, *, num_tokens=None, quantize=None,
                      wire_library=None, wire_storage=None):
        """Quantize once and transport paired FP8/scale packets with fused Dispatch."""
        if wire_library is not None:
            raise ValueError("Omit wire_library to use the installed fused MoonEP MXFP8 Dispatch")

        from .mxfp8_transport import Mxfp8Transport

        transport = getattr(self, "_mxfp8_transport", None)
        if transport is None:
            transport = Mxfp8Transport(self, wire_storage=wire_storage)
            self._mxfp8_transport = transport
        return transport.dispatch(hidden_sh, route_weights_sk, topk_experts_sk,
                                  tokens_per_expert, num_tokens=num_tokens, quantize=quantize)

    def dispatch(
        self,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        tokens_per_expert: torch.Tensor | None = None,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        inter_rank_sync: bool = True,
        zero_copy: bool = False,
        reuse_outputs: bool = False,
        num_tokens: int | None = None,
    ):
        """dispatch fwd: run planning (unless reusing a plan) and scatter tokens
        to their expert-grouped positions on remote ranks.

        Same contract as ``moonep.api.Buffer.dispatch``; ``zero_copy`` returns
        views of the local symmetric shard (which remote ranks have written
        into via the peer address).

        ``reuse_outputs`` keeps the plan/cu_seqlens and the non-zero-copy output
        tensors on the Buffer instead of allocating them per call: the host-side
        allocator traffic disappears from the per-layer path. The returned
        objects are then only valid until the next ``dispatch`` on this Buffer
        (a single in-flight call per Buffer, which is how the engine drives it),
        and the tensor tails past the dispatched rows are stale by design --
        consumers must key off ``group_list``/``cu_seqlens`` rather than read
        the whole tensor.
        """
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        # Real (pre-pad) token bound for this call. None/0 keeps the legacy
        # full-capacity behavior (every padded row is planned and scattered).
        ctx['num_valid_tokens'] = int(num_tokens) if num_tokens else 0

        if plan is None:
            assert topk_experts_sk is not None and tokens_per_expert is not None
            topk_flat = topk_experts_sk.reshape(-1)
            assert topk_flat.dtype == torch.int32 and topk_flat.numel() == int(ctx['N'])
            assert tokens_per_expert.dtype == torch.int32
            assert tokens_per_expert.numel() == int(ctx['E']) and tokens_per_expert.is_contiguous()
            if reuse_outputs:
                plan, cu_seqlens = self._reused_plan_outputs(ctx)
            else:
                plan, cu_seqlens = allocate_planning_outputs(ctx)
            planning_args = (topk_flat, tokens_per_expert, cu_seqlens)
        else:
            cu_seqlens = None
            planning_args = None
            assert isinstance(plan, MoonEPCommPlan)

        if zero_copy:
            hidden_nvsh = ctx['hidden_buf_local']
            route_weights_nvs = (
                ctx['weights_buf_local'].view(torch.float32)
                if route_weights_sk is not None else None
            )
        elif reuse_outputs:
            hidden_nvsh = self._reused_output('hidden_nvsh', ctx['hidden_buf_local'])
            route_weights_nvs = (
                self._reused_output(
                    'route_weights_nvs',
                    None, shape=(int(ctx['NvS']),), dtype=torch.float32,
                    device=ctx['weights_buf'].device,
                )
                if route_weights_sk is not None else None
            )
        else:
            hidden_nvsh = torch.empty_like(ctx['hidden_buf_local'])
            route_weights_nvs = (
                torch.empty(ctx['NvS'], dtype=torch.float32, device=ctx['weights_buf'].device)
                if route_weights_sk is not None else None
            )

        # Both modes submit on the current stream. The optional event marks completion.
        self._run_dispatch_on_current_stream(
            ctx,
            hidden_sh,
            route_weights_sk,
            planning_args,
            plan,
            hidden_nvsh,
            route_weights_nvs,
            inter_rank_sync=inter_rank_sync,
            zero_copy=zero_copy,
        )
        if async_finish:
            done = torch_npu.npu.current_stream().record_event()
            return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done
        return hidden_nvsh, route_weights_nvs, cu_seqlens, plan

    def prefetch_weight(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        full_gate_weight: torch.Tensor | None = None,
        full_up_weight: torch.Tensor | None = None,
        full_down_weight: torch.Tensor | None = None,
    ):
        """Prefetch the remote expert weights selected by ``plan`` into the
        local prefetch slots (dispatch fwd, weight side)."""
        weight_prefetch_args = (full_gate_weight, full_up_weight, full_down_weight)
        assert all(w is not None for w in weight_prefetch_args), \
            "prefetch_weight tensors must be provided together"
        return self.prefetch_projections(
            plan=plan,
            projections=weight_prefetch_args,
            async_finish=async_finish,
        )

    def prefetch_projections(
        self,
        plan: MoonEPCommPlan | None,
        projections: Sequence[torch.Tensor],
        async_finish: bool = False,
    ):
        """Prefetch an arbitrary non-empty sequence of expert projections.

        Every projection is a contiguous bf16 ``[E+B, M, N]`` tensor with
        ``_moonep_owner_source_va`` and ``_moonep_slot_source_va`` attached.
        ``M`` and ``N`` are derived per projection, so FC1 ``[hidden, ffn]``
        and FC2 ``[ffn, hidden]`` may be supplied in the same call.
        This is the minimal framework-facing API; ``prefetch_weight`` remains
        the three-projection compatibility wrapper.

        Source home weights must be published before this call and remain
        unchanged until the returned event/current-stream work completes.
        Prefetch inserts no cross-rank barriers. Cross-stream consumers and
        slot reuse require explicit event dependencies from the caller.
        """
        ctx = self._require_ctx()
        assert isinstance(plan, MoonEPCommPlan), \
            "Buffer.prefetch_projections: plan is required"
        assert isinstance(projections, Sequence) and len(projections) > 0, \
            "prefetch_projections requires a non-empty projection sequence"
        projections = tuple(projections)
        for projection in projections:
            assert projection.dtype == torch.bfloat16 and projection.is_contiguous()
            assert projection.ndim == 3
            assert int(projection.shape[0]) == int(ctx['E']) + int(ctx['B'])
            assert all(int(dimension) > 0 for dimension in projection.shape[1:])

        self._run_prefetch_weight_on_current_stream(
            ctx,
            plan.experts_to_copy,
            projections,
        )
        if async_finish:
            return torch_npu.npu.current_stream().record_event()
        return None


    supports_prefix_publish = True

    def combine_weighted(
        self, plan, hidden_nvsh, source_topk_weights_sk, *,
        num_tokens, inter_rank_sync=True, zero_copy=False,
        fused_publish=False, row_counts=None, clear_publish_tail=True,
    ):
        """FP32 multiply/accumulate, one final BF16 cast (MTE/UDMA).
        source weights are local to the original token rank; no weight RMA.
        Calls and scratch reuse must remain ordered on the current NPU stream.
        Fused publication copies valid BF16 rows to SHMEM. Optional int64
        row_counts stay on the device. clear_publish_tail=False permits
        leaving the remaining capacity unchanged. Use it only with plans
        whose reads are confined to the published prefix on every rank.
        Legacy calls and zero-copy semantics are unchanged.
        """
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        capacity, hidden_size, valid_tokens = _validate_weighted_combine_inputs(
            ctx, plan, hidden_nvsh, source_topk_weights_sk,
            num_tokens=num_tokens, fused_publish=fused_publish, zero_copy=zero_copy, row_counts=row_counts,
        )
        ctx["num_valid_tokens"] = valid_tokens
        if fused_publish:
            publisher = getattr(self, "_combine_publisher", None)
            if publisher is None:
                from .combine_publish import CombinePublisher

                publisher = self._combine_publisher = CombinePublisher()
            publisher.publish(
                hidden_nvsh, ctx["hidden_buf_local"], row_counts,
                clear_tail=clear_publish_tail,
            )
        elif zero_copy:
            if hidden_nvsh.data_ptr() != ctx["hidden_buf_local"].data_ptr():
                raise ValueError("zero_copy hidden input must alias the symmetric local shard")
        else:
            ctx["hidden_buf_local"].copy_(hidden_nvsh)
        if inter_rank_sync:
            cross_rank_barrier(ctx, None)
        output = torch.empty(capacity, hidden_size, dtype=torch.bfloat16, device=hidden_nvsh.device)
        ctx["kernels"]["combine"].compute_weighted(ctx, output, plan, source_topk_weights_sk)
        return output, None, None

    def combine(
        self,
        plan: MoonEPCommPlan | None = None,
        hidden_nvsh: torch.Tensor | None = None,
        route_weights_nvs: torch.Tensor | None = None,
        async_finish: bool = False,
        inter_rank_sync: bool = True,
        *,
        zero_copy: bool = False,
        num_tokens: int | None = None,
    ):
        """combine fwd: gather expert outputs from the symmetric shard and
        K-sum back to token-major [S, H]. Also serves as dispatch bwd."""
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        # Real (pre-pad) token bound; must match the dispatch that produced
        # ``plan`` (the combine walks exactly the rows planning assigned).
        ctx['num_valid_tokens'] = int(num_tokens) if num_tokens else 0

        assert isinstance(plan, MoonEPCommPlan), "Buffer.combine: plan is required"

        assert hidden_nvsh is not None
        assert hidden_nvsh.dtype == torch.bfloat16
        assert hidden_nvsh.is_contiguous()
        assert tuple(hidden_nvsh.shape) == (int(ctx['NvS']), int(ctx['H']))
        if route_weights_nvs is not None:
            assert route_weights_nvs.dtype == torch.float32
            assert route_weights_nvs.is_contiguous()
            assert tuple(route_weights_nvs.shape) == (int(ctx['NvS']),)
        if zero_copy:
            assert hidden_nvsh.data_ptr() == ctx['hidden_buf_local'].data_ptr(), (
                "combine(zero_copy=True): hidden_nvsh must alias the shard view "
                "returned by dispatch(zero_copy=True)"
            )
            if route_weights_nvs is not None:
                assert route_weights_nvs.data_ptr() == \
                    ctx['weights_buf_local'].data_ptr(), (
                    "combine(zero_copy=True): route_weights_nvs must alias "
                    "the weights view returned by dispatch(zero_copy=True)"
                )

        hidden_sh = torch.empty(
            int(ctx['S']),
            int(ctx['H']),
            dtype=hidden_nvsh.dtype,
            device=hidden_nvsh.device,
        )
        route_weights_sk = (
            torch.empty(
                int(ctx['S']),
                int(ctx['K']),
                dtype=torch.float32,
                device=hidden_nvsh.device,
            )
            if route_weights_nvs is not None else None
        )

        self._run_combine_on_current_stream(
            ctx,
            hidden_sh,
            plan,
            hidden_nvsh,
            route_weights_nvs,
            route_weights_sk,
            inter_rank_sync=inter_rank_sync,
            zero_copy=zero_copy,
        )
        done = torch_npu.npu.current_stream().record_event() if async_finish else None
        return hidden_sh, route_weights_sk, done


class _CapacityView(Buffer):
    """A serial-use logical tier with its own plan, outputs and prefetch state."""

    def __init__(self, owner: Buffer, capacity: int):
        physical = owner._require_ctx()
        rows = capacity * physical["K"]
        blocks = _planning_num_sms(physical["num_sms"], rows)
        local_elems, symmetric_bytes = planning_workspace_sizes(
            capacity, physical["K"], physical["E"], rows, physical["R"], blocks
        )
        if (local_elems > physical["planning_workspace"].numel()
                or symmetric_bytes > physical["kernels"]["planning"]._ws_bytes):
            raise ValueError("planning workspace exceeds the maximum tier allocation")

        # This context is copied at pool construction, before any dispatch.
        # Only storage and stateless kernel objects are shared. Lazy output
        # caches and per-call hooks are created independently on each Buffer.
        hidden = physical["hidden_buf"][:rows]
        weights = physical["weights_buf"][:rows]
        self._ctx = dict(physical, S=capacity, N=rows, NvS=rows,
                         planning_num_sms=blocks,
                         planning_workspace=physical["planning_workspace"][:local_elems],
                         hidden_buf=hidden, hidden_buf_local=hidden,
                         weights_buf=weights, weights_buf_local=weights,
                         shmem_footprint_bytes=0)
        self._owner = owner
        self._comm_stream = owner._comm_stream
        self.comm_stream_priority = owner.comm_stream_priority
        self.enable_pdl = owner.enable_pdl
        self.explicitly_destroy = owner.explicitly_destroy
        self._shmem_ready = False
        self._destroyed = False
        owner._capacity_views.add(self)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._ctx = None
        self._comm_stream = None
        self._owner._capacity_views.discard(self)
        self._owner = None
