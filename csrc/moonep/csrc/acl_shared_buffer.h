#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>
#include "ascend_moonep/udma_qp_layout.h"

namespace ascend_moonep {

// 初始化/终结（DEFAULT bootstrap，所有 rank 传相同 ip_port，不依赖 MPI）。
// 幂等：已初始化则直接返回 0。
int acl_shmem_init(int my_pe, int n_pes, int64_t local_mem_size,
                   const std::string& ip_port, int device_id);
int acl_shmem_finalize();

// UID bootstrap：rank0 生成 UID（返回原始字节），其余 rank 从广播收到后调
// acl_shmem_init_uid。UID 由调用方在 Python 层用 dist 在 group 内广播，
// 天然限定对称空间作用域（无需手动分配 ip_port）。
std::string acl_shmem_get_unique_id();
int acl_shmem_init_uid(int my_pe, int n_pes, int64_t local_mem_size,
                       const std::string& uid_bytes, int device_id);

// 对称分配本地 chunk。返回 (keepalive_tensor, -1, -1)：
//   keepalive：本地 chunk 的 tensor（data_ptr = chunk 地址），销毁时自动 aclshmem_free；
//   fd / owned_handle：shmem 无跨进程 fd 与 mem handle，固定占位 -1。
std::tuple<at::Tensor, int64_t, int64_t> acl_dist_alloc(
    const std::vector<int64_t>& shape, at::ScalarType dtype);

// 构造跨 rank 的连续视图。local_ptr 是本地 chunk 地址（keepalive.data_ptr()），
// local_rank 须与 shmem my_pe 一致。返回 shape = [world_size] + chunk_shape 的
// tensor，stride[0] = shmem_rank_stride() / elem_size，即 rank s 的 chunk 首地址
// = data_ptr + s * shmem_rank_stride()。视图不拥有内存。
at::Tensor acl_dist_map(const std::vector<int64_t>& chunk_shape,
                        at::ScalarType dtype, int64_t local_ptr,
                        int64_t local_rank, int64_t world_size);

// host 侧：把本地对称地址换算成 pe 上的对称地址（等价 shmem 的 aclshmem_ptr）。
int64_t acl_shmem_ptr(int64_t local_ptr, int pe);

// host 侧 RMA（包装 shmem 的 on_stream 变体，流异步）：
//   put: dst_local 是本地对称地址（shmem 按 pe 翻译到对端），src 是本地设备地址
//   get: src_local 是本地对称地址（按 pe 翻译），dst 是本地设备地址
//   stream: aclrtStream 句柄（整数形式），传 0 用默认流。
void acl_shmem_putmem(int64_t dst_local, int64_t src, int64_t nbytes, int pe,
                      int64_t stream);
void acl_shmem_getmem(int64_t dst, int64_t src_local, int64_t nbytes, int pe,
                      int64_t stream);

// shmem barrier：全局等所有 rank，并保证 pending RMA 完成（on_stream 后必调）。
void acl_shmem_barrier_all();

// ================================================================
// CANN VMM（aclrt* 物理分配 + shareable VA，供 buffer-backed shmem init）
// ================================================================
// 低层原语：handle 以 int64（内部 reinterpret_cast<void*>）传递，device_id 为 NPU id。
int64_t acl_vmm_granularity(int64_t device_id);
int64_t acl_vmm_malloc_physical(int64_t size, int64_t device_id);
void acl_vmm_free_physical(int64_t handle);
int64_t acl_vmm_reserve(int64_t size);
void acl_vmm_release(int64_t va);
void acl_vmm_map(int64_t va, int64_t size, int64_t handle, int64_t offset);
void acl_vmm_unmap(int64_t va);
void acl_vmm_set_access(int64_t va, int64_t size, int64_t device_id);
int64_t acl_vmm_export_shareable(int64_t handle);
int64_t acl_vmm_import_shareable(int64_t shareable, int64_t device_id);
// 导出 Fabric V2 shareable handle（Ascend950：由 caller 提供，shmem 不再 export）。
// 返回 64 字节 aclrtMemFabricHandle 的原始字节。
std::string acl_vmm_export_fabric(int64_t handle);
// 高层事务：malloc→reserve→map→set_access→export（任一步失败回滚 unmap→release→free）。
// 返回 (source_va, mem_handle, shareable_handle, size, fabric_bytes)：
//   - Ascend950（Fabric）：shareable_handle=0（不导 V1），fabric_bytes 为 64B Fabric
//     handle（shmem init_with_buffers 直接用它，不再 re-export）；
//   - 910/legacy：shareable_handle 为 V1，fabric_bytes 为空。
std::tuple<int64_t, int64_t, int64_t, int64_t, std::string> acl_vmm_alloc_source(
    int64_t size, int64_t device_id);
void acl_vmm_free_source(int64_t va, int64_t handle);

// ================================================================
// shmem buffer-heap（PR-653：aclshmemx_init_attr_with_buffers）
// ================================================================
// mem_type: 0=HOST_SIDE, 1=DEVICE_SIDE（默认 DEVICE_SIDE）。
int64_t acl_shmem_get_heap_base(int64_t mem_type);
// 把已注册进 buffer-backed 对称空间的本地 VA 翻译成本地对称地址；0 = 未注册。
int64_t acl_shmem_get_buffer_ptr(int64_t local_va);
// descriptors = [(addr, size, mem_handle, fabric_bytes), ...]，对齐新
// aclshmemx_buffer_desc_t（64B）：mem/fabric handle 均为空/0 时 optional_attr 置空，
// 由 shmem 从 addr 保留分配句柄；否则透传 caller 提供的物理/fabric 句柄
// （fabric_bytes 非空时 shmem 直接用它，不再 export）。
// 两种 bootstrap：
//   acl_shmem_init_with_buffers        —— UID bootstrap（单机，rank0 生成 UID 经
//     Python 层 dist 广播，ACLSHMEMX_INIT_WITH_UNIQUEID）；
//   acl_shmem_init_with_buffers_ip_port —— ip_port/DEFAULT bootstrap（多机，全体
//     rank 传同一 "tcp://<ip>:<port>"，ACLSHMEMX_INIT_WITH_DEFAULT）。
int acl_shmem_init_with_buffers(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma = false, uint32_t qp_count = 0,
    bool prefetch_overlap = false);
int acl_shmem_init_with_buffers_ip_port(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& ip_port,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma = false, uint32_t qp_count = 0,
    bool prefetch_overlap = false);
std::vector<int64_t> acl_shmem_plan_udma_qp_layout(
    bool enable_udma, uint32_t qp_count, bool prefetch_overlap);
std::vector<int64_t> acl_shmem_udma_qp_layout();
const UdmaQpLayout& CurrentUdmaQpLayout();
void acl_shmem_barrier_all_on_stream(int64_t stream);
}
