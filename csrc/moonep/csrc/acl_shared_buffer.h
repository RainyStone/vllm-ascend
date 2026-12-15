#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>
#include "ascend_moonep/udma_qp_layout.h"

namespace ascend_moonep {

int acl_shmem_finalize();

// Generate bootstrap bytes on rank 0 for broadcast to the SHMEM group.
std::string acl_shmem_get_unique_id();

// Wait for all SHMEM ranks and outstanding remote memory operations.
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
// 导出 Fabric V2 shareable handle（Ascend950：由 caller 提供，shmem 不再 export）。
// 返回 64 字节 aclrtMemFabricHandle 的原始字节。
std::string acl_vmm_export_fabric(int64_t handle);
// 高层事务：malloc→reserve→map→set_access→export（任一步失败回滚 unmap→release→free）。
// 返回 (source_va, mem_handle, 0, size, fabric_bytes)。第三个字段为原生扩展的保留位。
// fabric_bytes 是供 SHMEM 初始化使用的 64 字节 Fabric V2 句柄。
std::tuple<int64_t, int64_t, int64_t, int64_t, std::string> acl_vmm_alloc_source(
    int64_t size, int64_t device_id);
void acl_vmm_free_source(int64_t va, int64_t handle);

// ================================================================
// shmem buffer-heap（aclshmemx_init_attr_with_buffers）
// ================================================================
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
}
