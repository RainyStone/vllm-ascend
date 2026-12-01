#include "acl_shared_buffer.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

#include "acl/acl.h"
#include "shmem.h"
#include "ascend_moonep/kernels/launch.h"

namespace ascend_moonep {

namespace {

// 记录本进程是通过哪条 shmem init 路径初始化的。五条入口（acl_shmem_init /
// acl_shmem_init_uid / acl_shmem_init_with_buffers /
// acl_shmem_init_with_buffers_ip_port）用同一个 aclshmemx_init_status() 幂等检查
// 时无法区分路径，会掩盖"两条路径混用"的冲突（buffer-backed 堆 + legacy
// UID/ip_port 堆，或两种 buffer bootstrap）。这里用路径枚举显式区分：
//   同路径重复 init → 幂等返回 0；
//   异路径 init       → 抛错（不允许混用）；
//   已被外部模块初始化（本文件未记录路径）→ 抛错，避免二次 init 被静默吞掉。
enum class InitPath : int {
    NONE = 0,
    LEGACY_IPP,
    LEGACY_UID,
    BUFFERED,      // buffer-backed，UID bootstrap（单机）
    BUFFERED_IPP   // buffer-backed，ip_port/DEFAULT bootstrap（多机）
};
InitPath g_init_path = InitPath::NONE;
int g_finalize_failure_rc = 0;
// Published only after successful collective init; immutable until finalize.
UdmaQpLayout g_udma_qp_layout;

void ValidateUdmaPrefetchOverlap(bool enabled) {
    if (!enabled) {
        return;
    }
#if !defined(VLLM_MOONEP_ACLNN)
    TORCH_CHECK(prefetch_udma_direct_qp_supported(),
                "UDMA prefetch overlap requires an Ascend950 direct-mode kernel build");
#endif
    // Prefetch is barrier-free unconditionally; direct-QP capability is
    // still mandatory before dedicated overlap queues may be initialized.
}

static_assert(sizeof(aclshmemx_buffer_optional_attr_t) == 64,
              "unexpected aclshmemx_buffer_optional_attr_t ABI size");
static_assert(alignof(aclshmemx_buffer_optional_attr_t) == alignof(uint64_t),
              "unexpected aclshmemx_buffer_optional_attr_t ABI alignment");
static_assert(sizeof(aclshmemx_buffer_desc_t) == 64,
              "unexpected aclshmemx_buffer_desc_t ABI size");
static_assert(alignof(aclshmemx_buffer_desc_t) == alignof(uint64_t),
              "unexpected aclshmemx_buffer_desc_t ABI alignment");
static_assert(std::is_same_v<
                  decltype(aclshmemx_buffer_optional_attr_t::mem_handle),
                  aclshmemx_drv_mem_handle_t>,
              "unexpected aclshmemx buffer mem_handle field type");
static_assert(std::is_same_v<
                  decltype(aclshmemx_buffer_optional_attr_t::fabric_handle),
                  aclshmemx_mem_fabric_handle_t>,
              "unexpected aclshmemx buffer fabric_handle field type");

// 返回 true 表示调用方应继续执行 init；返回 false 表示同路径幂等（直接返回 0）。
// 已初始化但路径不同/未知时抛错。
bool acquire_init_path(InitPath requested) {
    TORCH_CHECK(g_finalize_failure_rc == 0,
        "shmem process is poisoned by a prior aclshmem_finalize failure (rc=",
        g_finalize_failure_rc,
        "); do not reinitialize or release caller-owned VMM backing");
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED) {
        return true;  // 尚未初始化，可以继续
    }
    if (g_init_path == InitPath::NONE) {
        TORCH_CHECK(false,
            "shmem is already initialized before any ascend_moonep._C init "
            "(e.g. by MindSpeed libmoonep_symmetric_allocator or the shmem "
            "Python package); two shmem init paths must not mix — collect all "
            "descriptors into a single init_with_buffer instead");
    }
    TORCH_CHECK(g_init_path == requested,
        "shmem already initialized via a different path (requested path ",
        static_cast<int>(requested), ", current path ",
        static_cast<int>(g_init_path),
        "); two shmem init paths must not mix");
    return false;  // 同路径幂等
}

int64_t elem_size(at::ScalarType dtype) {
    return static_cast<int64_t>(c10::elementSize(dtype));
}

// 对称堆的 rank 间距 ALIGNED = ALIGN_UP(heap_size, 1GB)。
// 用 aclshmem_ptr 推算：本 rank 堆基址与相邻 PE 堆基址的差的绝对值。
// 注意：对最后一个 rank，(pe+1)%npes 会绕回前面的 rank（地址更小），差为负，
// 取绝对值后仍是 ALIGNED。
int64_t shmem_rank_stride() {
    const int npes = aclshmem_n_pes();
    const int pe = aclshmem_my_pe();
    if (npes <= 1) {
        return static_cast<int64_t>(1) << 30;  // 单 rank 无远程，回退 1GB
    }
    void* hb = aclshmemx_get_heap_base();
    TORCH_CHECK(hb != nullptr, "shmem not initialized or heap base is null");
    void* hb_next = aclshmem_ptr(hb, (pe + 1) % npes);
    TORCH_CHECK(hb_next != nullptr, "aclshmem_ptr(heap_base, next_pe) failed");
    const int64_t stride = std::llabs(
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(hb_next) -
                             reinterpret_cast<uintptr_t>(hb)));
    TORCH_CHECK(stride > 0, "invalid shmem rank stride: ", stride);
    return stride;
}

// 计算跨 rank 视图的 sizes / strides：
//   sizes[0]   = world_size
//   strides[0] = stride_elem（rank 间步长，单位元素）
//   sizes[i+1] = chunk_shape[i]，strides[i+1] = chunk 内层连续 stride
void build_view_meta(const std::vector<int64_t>& chunk_shape,
                     int64_t world_size, int64_t stride_elem,
                     std::vector<int64_t>& sizes,
                     std::vector<int64_t>& strides) {
    const size_t ndim = chunk_shape.size();
    sizes.resize(ndim + 1);
    strides.resize(ndim + 1);
    sizes[0] = world_size;
    strides[0] = stride_elem;
    int64_t acc = 1;
    for (size_t i = ndim; i-- > 0;) {
        sizes[i + 1] = chunk_shape[i];
        strides[i + 1] = acc;
        acc *= chunk_shape[i];
    }
}

}  // namespace

// 确保 ACL 环境就绪，并验证宿主已选择的物理设备。
// 若宿主（如 torch_npu）已初始化 ACL，aclInit 会返回非成功（重复初始化），
// 此时只要当前设备可查询即可继续。
// device_id 是物理 NPU id，与 EP subgroup 内的 my_pe 没有映射关系。
// 这里绝不 set_device：设备选择必须由 torchrun/宿主在建立
// tensor/VMM 之前完成，否则 8-rank EP2 的 subgroup PE 0/1 会错切到 NPU 0/1。
void ensure_acl_ready(int device_id) {
    aclError acl_err = aclInit(nullptr);
    int32_t current_device = -1;
    aclError get_err = aclrtGetDevice(&current_device);
    TORCH_CHECK(get_err == ACL_SUCCESS && current_device >= 0,
                "aclrtGetDevice failed with ", get_err,
                " after aclInit returned ", acl_err,
                "; the host must select a physical NPU before shmem init");
    TORCH_CHECK(device_id < 0 || current_device == device_id,
                "current physical NPU ", current_device,
                " does not match device_id ", device_id,
                "; EP my_pe must not be used as a device id");
}

int acl_shmem_init(int my_pe, int n_pes, int64_t local_mem_size,
                   const std::string& ip_port, int device_id) {
    if (!acquire_init_path(InitPath::LEGACY_IPP)) {
        return 0;  // 同路径幂等
    }
    TORCH_CHECK(n_pes > 0 && my_pe >= 0 && my_pe < n_pes,
                "invalid shmem init args: my_pe=", my_pe, " n_pes=", n_pes);
    TORCH_CHECK(!ip_port.empty(),
                "ip_port must be provided for shmem default bootstrap");
    TORCH_CHECK(ip_port.size() + 1 <= ACLSHMEM_MAX_IP_PORT_LEN,
                "ip_port too long: ", ip_port);

    ensure_acl_ready(device_id);

    aclshmemx_init_attr_t attr;  // option_attr/comm_args 已有默认值
    attr.my_pe = my_pe;
    attr.n_pes = n_pes;
    attr.local_mem_size = static_cast<uint64_t>(local_mem_size);
    std::strncpy(attr.ip_port, ip_port.c_str(), ACLSHMEM_MAX_IP_PORT_LEN - 1);
    attr.ip_port[ACLSHMEM_MAX_IP_PORT_LEN - 1] = '\0';
    // 显式指定 op 引擎为 MTE，对标原 shmem Python 包 ipport 路径的
    // option_attr.data_op_engine_type = OpEngineType.MTE；不依赖
    // aclshmemx_init_attr_t 默认成员初始化器（默认值一旦被改会静默变化）。
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;

    const int rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    TORCH_CHECK(rc == 0,
                "aclshmemx_init_attr failed with ", rc,
                " (my_pe=", my_pe, ", n_pes=", n_pes,
                ", local_mem_size=", local_mem_size, ", ip_port=", ip_port, ")");
    g_init_path = InitPath::LEGACY_IPP;
    return rc;
}

int acl_shmem_finalize() {
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED) {
        return g_finalize_failure_rc;
    }
    const int rc = aclshmem_finalize();
    if (rc == 0) {
        g_init_path = InitPath::NONE;
        g_finalize_failure_rc = 0;
        g_udma_qp_layout = {};
    } else {
        g_finalize_failure_rc = rc;
    }
    return rc;
}

// 仅 rank0 调用：生成一个跨进程共享的 UID（原始字节），由 Python 层用
// dist.broadcast_object_list 在 group 内广播给其他 rank。
std::string acl_shmem_get_unique_id() {
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    const int rc = aclshmemx_get_uniqueid(&uid);
    TORCH_CHECK(rc == 0, "aclshmemx_get_uniqueid failed with ", rc);
    return std::string(reinterpret_cast<char*>(&uid), sizeof(uid));
}

// UID bootstrap 初始化：uid_bytes 是 rank0 生成、经 group 广播的同一个 UID。
// 对称空间作用域由 Python 层的广播范围（group）决定，无需 ip_port。
int acl_shmem_init_uid(int my_pe, int n_pes, int64_t local_mem_size,
                       const std::string& uid_bytes, int device_id) {
    if (!acquire_init_path(InitPath::LEGACY_UID)) {
        return 0;  // 同路径幂等
    }
    TORCH_CHECK(n_pes > 0 && my_pe >= 0 && my_pe < n_pes,
                "invalid shmem init args: my_pe=", my_pe, " n_pes=", n_pes);
    TORCH_CHECK(uid_bytes.size() == sizeof(aclshmemx_uniqueid_t),
                "uid_bytes size (", uid_bytes.size(),
                ") != sizeof(aclshmemx_uniqueid_t) (",
                sizeof(aclshmemx_uniqueid_t), ")");
    ensure_acl_ready(device_id);

    aclshmemx_uniqueid_t uid;
    std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
    aclshmemx_init_attr_t attr;
    const int rc = aclshmemx_set_attr_uniqueid_args(
        my_pe, n_pes, static_cast<int64_t>(local_mem_size), &uid, &attr);
    TORCH_CHECK(rc == 0, "aclshmemx_set_attr_uniqueid_args failed with ", rc);

    const int init_rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    TORCH_CHECK(init_rc == 0,
                "aclshmemx_init_attr(UNIQUEID) failed with ", init_rc,
                " (my_pe=", my_pe, ", n_pes=", n_pes,
                ", local_mem_size=", local_mem_size, ")");
    g_init_path = InitPath::LEGACY_UID;
    return init_rc;
}

std::tuple<at::Tensor, int64_t, int64_t> acl_dist_alloc(
    const std::vector<int64_t>& shape, at::ScalarType dtype) {
    TORCH_CHECK(!shape.empty(), "shape must be non-empty");
    int64_t numel = 1;
    for (int64_t d : shape) {
        TORCH_CHECK(d > 0, "shape dims must be positive, got ", d);
        numel *= d;
    }
    const int64_t nbytes = numel * elem_size(dtype);

    void* ptr = aclshmem_malloc(static_cast<size_t>(nbytes));
    TORCH_CHECK(ptr != nullptr,
                "aclshmem_malloc(", nbytes, " bytes) failed; check shmem "
                "local_mem_size covers the symmetric allocations");

    // RAII：tensor 销毁时自动 aclshmem_free（对标 CUDA 版 make_vmm_tensor）。
    auto deleter = [](void* p) {
        if (p != nullptr) {
            aclshmem_free(p);
        }
    };
    at::Tensor keepalive = at_npu::native::from_blob(
        ptr, shape, deleter, at::TensorOptions().dtype(dtype));
    // shmem 无跨进程 fd 和 mem handle，占位 -1。
    return {std::move(keepalive), -1, -1};
}

at::Tensor acl_dist_map(const std::vector<int64_t>& chunk_shape,
                        at::ScalarType dtype, int64_t local_ptr,
                        int64_t local_rank, int64_t world_size) {
    TORCH_CHECK(world_size > 0 && local_rank >= 0 && local_rank < world_size,
                "invalid rank args: local_rank=", local_rank,
                " world_size=", world_size);
    TORCH_CHECK(local_rank == aclshmem_my_pe(),
                "local_rank (", local_rank, ") != shmem my_pe (",
                aclshmem_my_pe(), "); shmem init must use the same rank ids");

    const int64_t stride_bytes = shmem_rank_stride();
    const int64_t elem = elem_size(dtype);
    TORCH_CHECK(stride_bytes % elem == 0,
                "shmem rank stride (", stride_bytes,
                ") not divisible by element size (", elem, ")");

    // 视图首地址 = rank0 的 chunk 地址。对称堆连续，rank s 的 chunk =
    // ptr0 + s * stride_bytes。
    const int64_t ptr0 = local_ptr - local_rank * stride_bytes;

    std::vector<int64_t> sizes, strides;
    build_view_meta(chunk_shape, world_size, stride_bytes / elem, sizes,
                    strides);

    // 视图不拥有内存（纯引用），deleter 为 no-op；物理内存由各 rank 的
    // keepalive 持有，调用方通过 `view._keepalive = keepalive` 绑定生命周期。
    at::Tensor view = at_npu::native::from_blob(
        reinterpret_cast<void*>(ptr0), sizes, strides, [](void*) {},
        at::TensorOptions().dtype(dtype));
    return view;
}

int64_t acl_shmem_ptr(int64_t local_ptr, int pe) {
    void* remote = aclshmem_ptr(reinterpret_cast<void*>(local_ptr), pe);
    TORCH_CHECK(remote != nullptr,
                "aclshmem_ptr(", local_ptr, ", pe=", pe, ") failed");
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(remote));
}

void acl_shmem_putmem(int64_t dst_local, int64_t src, int64_t nbytes, int pe,
                      int64_t stream) {
    aclshmemx_putmem_on_stream(
        reinterpret_cast<void*>(dst_local), reinterpret_cast<void*>(src),
        static_cast<size_t>(nbytes), pe,
        reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(stream)));
}

void acl_shmem_getmem(int64_t dst, int64_t src_local, int64_t nbytes, int pe,
                      int64_t stream) {
    aclshmemx_getmem_on_stream(
        reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src_local),
        static_cast<size_t>(nbytes), pe,
        reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(stream)));
}

void acl_shmem_barrier_all() {
    aclshmem_barrier_all();
}

// ================================================================
// CANN VMM（aclrt* 物理分配 + shareable VA）
// ================================================================

// 构造 ACL 物理分配属性：HBM huge page、指定 device 的 DEVICE 内存。
aclrtPhysicalMemProp vmm_mem_prop(int64_t device_id) {
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location = aclrtMemLocation{
        static_cast<uint32_t>(device_id), ACL_MEM_LOCATION_TYPE_DEVICE};
    prop.reserve = 0;
    return prop;
}

int64_t acl_vmm_granularity(int64_t device_id) {
    aclrtPhysicalMemProp prop = vmm_mem_prop(device_id);
    size_t gran = 0;
    const aclError rc = aclrtMemGetAllocationGranularity(
        &prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &gran);
    TORCH_CHECK(rc == ACL_SUCCESS && gran > 0,
                "aclrtMemGetAllocationGranularity failed with ", rc,
                " (device_id=", device_id, ")");
    return static_cast<int64_t>(gran);
}

int64_t acl_vmm_malloc_physical(int64_t size, int64_t device_id) {
    TORCH_CHECK(size > 0, "vmm physical size must be positive, got ", size);
    aclrtDrvMemHandle handle = nullptr;
    aclrtPhysicalMemProp prop = vmm_mem_prop(device_id);
    const aclError rc = aclrtMallocPhysical(
        &handle, static_cast<size_t>(size), &prop, 0);
    TORCH_CHECK(rc == ACL_SUCCESS && handle != nullptr,
                "aclrtMallocPhysical(", size, ", device_id=", device_id,
                ") failed with ", rc);
    return reinterpret_cast<int64_t>(handle);
}

void acl_vmm_free_physical(int64_t handle) {
    const aclError rc =
        aclrtFreePhysical(reinterpret_cast<aclrtDrvMemHandle>(handle));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtFreePhysical failed with ", rc);
}

int64_t acl_vmm_reserve(int64_t size) {
    TORCH_CHECK(size > 0, "vmm reserve size must be positive, got ", size);
    void* va = nullptr;
    const aclError rc = aclrtReserveMemAddress(&va, static_cast<size_t>(size),
                                               0, nullptr, 0);
    TORCH_CHECK(rc == ACL_SUCCESS && va != nullptr,
                "aclrtReserveMemAddress(", size, ") failed with ", rc);
    return reinterpret_cast<int64_t>(va);
}

void acl_vmm_release(int64_t va) {
    const aclError rc =
        aclrtReleaseMemAddress(reinterpret_cast<void*>(va));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtReleaseMemAddress failed with ", rc);
}

void acl_vmm_map(int64_t va, int64_t size, int64_t handle, int64_t offset) {
    const aclError rc = aclrtMapMem(
        reinterpret_cast<void*>(va), static_cast<size_t>(size),
        static_cast<size_t>(offset),
        reinterpret_cast<aclrtDrvMemHandle>(handle), 0);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMapMem(va=", va, ", size=", size, ", offset=", offset,
                ") failed with ", rc);
}

void acl_vmm_unmap(int64_t va) {
    const aclError rc = aclrtUnmapMem(reinterpret_cast<void*>(va));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtUnmapMem(va=", va, ") failed with ", rc);
}

void acl_vmm_set_access(int64_t va, int64_t size, int64_t device_id) {
    aclrtMemAccessDesc desc{};
    desc.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
    desc.location = aclrtMemLocation{
        static_cast<uint32_t>(device_id), ACL_MEM_LOCATION_TYPE_DEVICE};
    const aclError rc = aclrtMemSetAccess(
        reinterpret_cast<void*>(va), static_cast<size_t>(size), &desc, 1);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMemSetAccess(va=", va, ", size=", size,
                ") failed with ", rc);
}

int64_t acl_vmm_export_shareable(int64_t handle) {
    uint64_t shareable = 0;
    const aclError rc = aclrtMemExportToShareableHandle(
        reinterpret_cast<aclrtDrvMemHandle>(handle),
        ACL_MEM_HANDLE_TYPE_NONE,
        ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, &shareable);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMemExportToShareableHandle failed with ", rc);
    return static_cast<int64_t>(shareable);
}

int64_t acl_vmm_import_shareable(int64_t shareable, int64_t device_id) {
    aclrtDrvMemHandle handle = nullptr;
    const aclError rc = aclrtMemImportFromShareableHandle(
        static_cast<uint64_t>(shareable), static_cast<int32_t>(device_id),
        &handle);
    TORCH_CHECK(rc == ACL_SUCCESS && handle != nullptr,
                "aclrtMemImportFromShareableHandle failed with ", rc);
    return reinterpret_cast<int64_t>(handle);
}

std::string acl_vmm_export_fabric(int64_t handle) {
    aclrtMemFabricHandle fabric{};
    const aclError rc = aclrtMemExportToShareableHandleV2(
        reinterpret_cast<aclrtDrvMemHandle>(handle),
        ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION,
        ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, &fabric);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMemExportToShareableHandleV2(FABRIC) failed with ", rc);
    return std::string(reinterpret_cast<const char*>(&fabric), sizeof(fabric));
}

std::tuple<int64_t, int64_t, int64_t, int64_t, std::string> acl_vmm_alloc_source(
    int64_t size, int64_t device_id) {
    const int64_t gran = acl_vmm_granularity(device_id);
    TORCH_CHECK(size > 0 && size % gran == 0,
                "vmm source size must be a positive multiple of granularity ",
                gran, ", got ", size);
    // Ascend950（Fabric）：同一物理句柄只能导出一次。buffer-backed shmem init 若
    // 在 descriptor 里收到 fabric_handle 就**不再 re-export**（见 shmem 的
    // ExportUserBufferHeap：has_fabric_handle 时直接用传入值），所以这里直接导出
    // Fabric V2 handle 交给 init_with_buffers；不再导 legacy V1。910/legacy 才导出
    // V1 shareable（供框架 legacy arena 登记用）。
    const char* soc = aclrtGetSocName();
    const bool fabric_soc = soc != nullptr &&
        std::string(soc).find("950") != std::string::npos;
    int64_t handle = 0;
    int64_t va = 0;
    bool mapped = false;
    try {
        handle = acl_vmm_malloc_physical(size, device_id);
        va = acl_vmm_reserve(size);
        acl_vmm_map(va, size, handle, 0);
        mapped = true;
        acl_vmm_set_access(va, size, device_id);
        if (fabric_soc) {
            std::string fabric = acl_vmm_export_fabric(handle);
            return {va, handle, 0, size, std::move(fabric)};
        }
        const int64_t shareable = acl_vmm_export_shareable(handle);
        return {va, handle, shareable, size, std::string()};
    } catch (...) {
        if (mapped) {
            try { acl_vmm_unmap(va); } catch (...) {}
        }
        if (va != 0) {
            try { acl_vmm_release(va); } catch (...) {}
        }
        if (handle != 0) {
            try { acl_vmm_free_physical(handle); } catch (...) {}
        }
        throw;
    }
}

void acl_vmm_free_source(int64_t va, int64_t handle) {
    // 顺序参照 MindSpeed AscendPhysicalAllocation.destroy：unmap→release→free。
    // 错误隔离：三步各自 try，失败继续后续，全部完成后若任一失败再抛。否则
    // unmap 一步抛错会跳过 release/free → 泄漏预留 VA 与物理句柄。
    std::string error;
    try {
        acl_vmm_unmap(va);
    } catch (const std::exception& e) {
        error += "unmap: ";
        error += e.what();
        error += "; ";
    }
    try {
        acl_vmm_release(va);
    } catch (const std::exception& e) {
        error += "release: ";
        error += e.what();
        error += "; ";
    }
    try {
        acl_vmm_free_physical(handle);
    } catch (const std::exception& e) {
        error += "free_physical: ";
        error += e.what();
        error += "; ";
    }
    if (!error.empty()) {
        TORCH_CHECK(false, "acl_vmm_free_source partially failed: ", error);
    }
}

// ================================================================
// shmem buffer-heap（PR-653）
// ================================================================

int64_t acl_shmem_get_heap_base(int64_t mem_type) {
    const aclshmem_mem_type_t t =
        (mem_type == 0) ? HOST_SIDE : DEVICE_SIDE;
    void* hb = aclshmemx_get_heap_base(t);
    TORCH_CHECK(hb != nullptr,
                "aclshmemx_get_heap_base(mem_type=", mem_type, ") failed");
    return reinterpret_cast<int64_t>(hb);
}

int64_t acl_shmem_get_buffer_ptr(int64_t local_va) {
    void* sym = aclshmemx_get_buffer_ptr(reinterpret_cast<void*>(local_va));
    // 未注册返回 0（由调用方报"未注册"），已注册返回本地对称地址。
    if (sym == nullptr) {
        return 0;
    }
    return reinterpret_cast<int64_t>(sym);
}

// 共享的 buffer-backed 初始化实现。两种 bootstrap（UID 单机 / ip_port 多机）共用
// descriptor 构造与 aclshmemx_init_attr_with_buffers 调用，仅 bootstrap_flags /
// init 属性不同：
//   ACLSHMEMX_INIT_WITH_UNIQUEID：uid_bytes 为 rank0 生成的 UID（经 Python 层
//     dist 广播），用 aclshmemx_set_attr_uniqueid_args 填 comm_args；
//   ACLSHMEMX_INIT_WITH_DEFAULT ：ip_port 为全体 rank 共享的 config store 地址
//     （"tcp://<ip>:<port>" 或 "tcp6://[ipv6]:<port>"），rank0 建 server、其余连
//     client（多机；user_buffer_mte 示例同款），comm_args 置空。
static int init_with_buffers_impl(
    InitPath path,
    aclshmemx_bootstrap_t bootstrap_flags,
    int my_pe,
    int n_pes,
    int64_t tail_bytes,
    int data_op_engine_type,
    const std::string& ip_port,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id,
    bool enable_udma,
    uint32_t qp_count,
    bool prefetch_overlap) {
    const auto layout = MakeUdmaQpLayout(enable_udma, qp_count, prefetch_overlap);
    ValidateUdmaPrefetchOverlap(prefetch_overlap);
    if (!acquire_init_path(path)) {
        TORCH_CHECK(SameUdmaQpLayout(layout, g_udma_qp_layout),
                    "SHMEM already initialized with a different UDMA QP layout; restart required");
        return 0;
    }
    TORCH_CHECK(n_pes > 0 && my_pe >= 0 && my_pe < n_pes,
                "invalid shmem init args: my_pe=", my_pe, " n_pes=", n_pes);
    TORCH_CHECK(!descriptors.empty(),
                "buffer-backed shmem init requires at least one descriptor");
    if (bootstrap_flags == ACLSHMEMX_INIT_WITH_DEFAULT) {
        TORCH_CHECK(!ip_port.empty(),
                    "ip_port must be provided for IP-port buffer-backed shmem init");
        TORCH_CHECK(ip_port.size() + 1 <= ACLSHMEM_MAX_IP_PORT_LEN,
                    "ip_port too long: ", ip_port);
    } else {
        TORCH_CHECK(uid_bytes.size() == sizeof(aclshmemx_uniqueid_t),
                    "uid_bytes size (", uid_bytes.size(),
                    ") != sizeof(aclshmemx_uniqueid_t) (",
                    sizeof(aclshmemx_uniqueid_t), ")");
    }
    ensure_acl_ready(device_id);

    aclshmemx_init_attr_t attr;  // option_attr 用默认成员初始化器（含版本号）
    if (bootstrap_flags == ACLSHMEMX_INIT_WITH_UNIQUEID) {
        aclshmemx_uniqueid_t uid;
        std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
        int rc = aclshmemx_set_attr_uniqueid_args(
            my_pe, n_pes, tail_bytes, &uid, &attr);
        TORCH_CHECK(rc == 0, "aclshmemx_set_attr_uniqueid_args failed with ", rc);
    } else {
        // DEFAULT/IP-port：按 user_buffer_mte 示例直接填 attr，comm_args 留空
        // （config store 从 attr.ip_port 解析，不再走 UID）。
        attr.my_pe = my_pe;
        attr.n_pes = n_pes;
        attr.local_mem_size = static_cast<uint64_t>(tail_bytes);
        std::copy_n(ip_port.data(), ip_port.size(), attr.ip_port);
        attr.ip_port[ip_port.size()] = '\0';
        attr.comm_args = nullptr;
    }
    attr.option_attr.data_op_engine_type =
        static_cast<data_op_engine_type_t>(data_op_engine_type);

    // UDMA: set QP count before init and ensure comm_args is non-null.
    if (enable_udma && layout.qp_count > 0) {
        int qp_rc = aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, layout.qp_count);
        TORCH_CHECK(qp_rc == 0,
                    "aclshmemx_set_qp_num failed with ", qp_rc,
                    " (qp_count=", layout.qp_count, ")");
        // UDMA requires comm_args to be a valid pointer (even for DEFAULT bootstrap).
        if (attr.comm_args == nullptr) {
            aclshmemx_uniqueid_t default_uid{};
            attr.comm_args = &default_uid;
        }
    }

    // 构造 optional attrs + native buffer descs（对齐 aclshmemx_buffer_desc_t）。
    std::vector<aclshmemx_buffer_optional_attr_t> optional_attrs(descriptors.size());
    std::vector<aclshmemx_buffer_desc_t> native_buffers(descriptors.size());
    // caller 提供的 Fabric V2 handle（64B）需在 init 期间存活：shmem 会 deep-copy，
    // 但 optional_attr.fabric_handle 指向这里的对象，因此用 vector 保活。
    std::vector<aclrtMemFabricHandle> fabric_handles(descriptors.size());
    for (size_t i = 0; i < descriptors.size(); ++i) {
        const int64_t addr = std::get<0>(descriptors[i]);
        const int64_t size = std::get<1>(descriptors[i]);
        const int64_t mem_handle = std::get<2>(descriptors[i]);
        const std::string& fabric_bytes = std::get<3>(descriptors[i]);
        TORCH_CHECK(addr > 0 && size > 0,
                    "descriptor[", i, "] requires a non-null addr and positive size");
        if (!fabric_bytes.empty()) {
            TORCH_CHECK(fabric_bytes.size() == sizeof(aclrtMemFabricHandle),
                        "descriptor[", i, "] fabric handle bytes size (",
                        fabric_bytes.size(), ") != sizeof(aclrtMemFabricHandle) (",
                        sizeof(aclrtMemFabricHandle), ")");
            std::memcpy(&fabric_handles[i], fabric_bytes.data(),
                        sizeof(aclrtMemFabricHandle));
        }

        auto& nb = native_buffers[i];
        nb.addr = reinterpret_cast<void*>(addr);
        nb.size = static_cast<uint64_t>(size);
        if (mem_handle != 0 || !fabric_bytes.empty()) {
            auto& optional = optional_attrs[i];
            optional.mem_handle = reinterpret_cast<aclshmemx_drv_mem_handle_t>(
                static_cast<uintptr_t>(mem_handle));
            if (!fabric_bytes.empty()) {
                // 传 fabric_handle → shmem 直接用它，不再 re-export（见 shmem 的
                // ExportUserBufferHeap：has_fabric_handle 分支直接用传入值）。
                optional.fabric_handle = &fabric_handles[i];
            }
            nb.optional_attr = &optional;
        } else {
            // VA-only：由 shmem 从 addr 保留分配句柄。
            nb.optional_attr = nullptr;
        }
    }

    const int init_rc = aclshmemx_init_attr_with_buffers(
        bootstrap_flags, &attr, native_buffers.data(), native_buffers.size());
    TORCH_CHECK(init_rc == 0,
                "aclshmemx_init_attr_with_buffers failed with ", init_rc,
                " (my_pe=", my_pe, ", n_pes=", n_pes, ", buffers=",
                native_buffers.size(), ")");
    g_udma_qp_layout = layout;
    g_init_path = path;
    return init_rc;
}

// UID bootstrap（单机）：rank0 生成 UID 经 Python 层广播，其余 rank 用同一 UID
// 初始化。对称空间作用域由广播范围（group）决定。
int acl_shmem_init_with_buffers(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    return init_with_buffers_impl(
        InitPath::BUFFERED, ACLSHMEMX_INIT_WITH_UNIQUEID, my_pe, n_pes,
        tail_bytes, data_op_engine_type, /*ip_port=*/"", uid_bytes,
        descriptors, device_id, enable_udma, qp_count, prefetch_overlap);
}

// IP-port/DEFAULT bootstrap（多机）：全体 rank 传同一个 ip_port
// （"tcp://<rank0_ip>:<port>"），rank0 建 config store server、其余连 client。
int acl_shmem_init_with_buffers_ip_port(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& ip_port,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    return init_with_buffers_impl(
        InitPath::BUFFERED_IPP, ACLSHMEMX_INIT_WITH_DEFAULT, my_pe, n_pes,
        tail_bytes, data_op_engine_type, ip_port, /*uid_bytes=*/"",
        descriptors, device_id, enable_udma, qp_count, prefetch_overlap);
}

const UdmaQpLayout& CurrentUdmaQpLayout() {
    return g_udma_qp_layout;
}

std::vector<int64_t> acl_shmem_plan_udma_qp_layout(
    bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    const auto layout = MakeUdmaQpLayout(enable_udma, qp_count, prefetch_overlap);
    ValidateUdmaPrefetchOverlap(prefetch_overlap);
    return {layout.qp_count, layout.dispatch_qp_count, layout.prefetch_qp};
}

std::vector<int64_t> acl_shmem_udma_qp_layout() {
    TORCH_CHECK(g_init_path == InitPath::BUFFERED || g_init_path == InitPath::BUFFERED_IPP,
                "Buffer-backed SHMEM is not initialized");
    return {g_udma_qp_layout.qp_count, g_udma_qp_layout.dispatch_qp_count,
            g_udma_qp_layout.prefetch_qp};
}

void acl_shmem_barrier_all_on_stream(int64_t stream) {
    aclshmemx_barrier_all_on_stream(
        reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(stream)));
}

}
