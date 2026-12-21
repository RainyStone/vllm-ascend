// SPDX-License-Identifier: Apache-2.0
#include "moonep_planning_torch_adpt.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "ascend_moonep/kernels/types.h"
#include "runtime/aclnn_buffer.h"
#include "runtime/runtime_state.h"

namespace {

void LaunchPlanningKernel(
    torch::Tensor topk_idx,
    torch::Tensor dst,
    torch::Tensor cu_seqlens,
    torch::Tensor experts_to_copy,
    torch::Tensor tpe_all,
    torch::Tensor tpe_prefix,
    torch::Tensor balance,
    torch::Tensor z_tensor,
    torch::Tensor alloc_tensor,
    torch::Tensor alloc_cumsum,
    torch::Tensor expert_offsets,
    torch::Tensor core_expert_counts,
    const ascend_moonep::PlanningTilingData& tiling,
    void* symmetric_buffer,
    int64_t symmetric_buffer_bytes,
    uint64_t ffts_addr,
    const c10::optional<torch::Tensor>& local_counts) {
    TORCH_CHECK(symmetric_buffer != nullptr,
                "planning symmetric_buffer must not be null");
    auto buf_topk_idx = ByteView(topk_idx);
    auto buf_local_counts = local_counts ? ByteView(*local_counts) : at::Tensor{};
    auto buf_symmetric_buffer = ByteView(symmetric_buffer, symmetric_buffer_bytes);
    auto buf_dst = ByteView(dst);
    auto buf_cu_seqlens = ByteView(cu_seqlens);
    auto buf_experts_to_copy = ByteView(experts_to_copy);
    auto buf_tpe_all = ByteView(tpe_all);
    auto buf_tpe_prefix = ByteView(tpe_prefix);
    auto buf_balance = ByteView(balance);
    auto buf_z_tensor = ByteView(z_tensor);
    auto buf_alloc_tensor = ByteView(alloc_tensor);
    auto buf_alloc_cumsum = ByteView(alloc_cumsum);
    auto buf_expert_offsets = ByteView(expert_offsets);
    auto buf_core_expert_counts = ByteView(core_expert_counts);
    const std::array<int64_t, 13> config = {
        tiling.rank, tiling.world_size, tiling.num_tokens, tiling.num_topk,
        tiling.num_experts, tiling.num_max_tokens_per_rank, tiling.num_prefetch_slots, tiling.block_dim,
        tiling.symmetric_tpe_offset, tiling.owner_reduce_tile_elems,
        tiling.num_valid_tokens, static_cast<int64_t>(tiling.load_stats_barrier_mode), static_cast<int64_t>(ffts_addr)
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepPlanning,
        buf_topk_idx, buf_local_counts, launch_config, buf_symmetric_buffer, buf_dst,
        buf_cu_seqlens, buf_experts_to_copy,
        buf_tpe_all, buf_tpe_prefix, buf_balance, buf_z_tensor, buf_alloc_tensor,
        buf_alloc_cumsum, buf_expert_offsets, buf_core_expert_counts);
}

constexpr int64_t kMinPlanningCores = 8;
constexpr int64_t kMaxPlanningCores = 56;
constexpr int64_t kMaxPlanningRanks = 1024;
constexpr int64_t kInt32Bytes = 4;
constexpr int64_t kUbAlignBytes = 32;
constexpr int64_t kAlignElems = kUbAlignBytes / kInt32Bytes;
constexpr int64_t kDstTileElems = 1024;
constexpr int64_t kRouteHistogramTileElems = 4096;
constexpr int64_t kDstSimtContextBytes = 64;
constexpr int64_t kPrefetchSimtMaxThreads = 1024;
constexpr int64_t kOwnerReduceMaxExperts = 64;
constexpr int64_t kOwnerReduceTotalBytes = kUbAlignBytes;
constexpr uint64_t kPlanningUbSizeBytes = 216 * 1024;
constexpr int64_t kCursorWorkerScratchRowElems = kAlignElems;

struct WorkspaceSlice {
    int64_t offset;
    int64_t size;
};

struct PlanningWorkspaceLayout {
    WorkspaceSlice tpe_all;
    WorkspaceSlice tpe_prefix;
    WorkspaceSlice balance;
    WorkspaceSlice z;
    WorkspaceSlice alloc;
    WorkspaceSlice alloc_cumsum;
    WorkspaceSlice expert_offsets;
    WorkspaceSlice core_expert_counts;
    int64_t total_elems;
};

int64_t AlignUp(int64_t value, int64_t alignment) {
    TORCH_CHECK(value >= 0 && alignment > 0, "invalid alignment operands");
    TORCH_CHECK(
        value <= std::numeric_limits<int64_t>::max() - (alignment - 1),
        "planning workspace size overflow");
    return ((value + alignment - 1) / alignment) * alignment;
}

int64_t AlignDown(int64_t value, int64_t alignment) {
    return (value / alignment) * alignment;
}

int64_t CheckedMul(int64_t lhs, int64_t rhs, const char* label) {
    TORCH_CHECK(lhs >= 0 && rhs >= 0, label, " dimensions must be non-negative");
    if (lhs == 0 || rhs == 0) {
        return 0;
    }
    TORCH_CHECK(
        lhs <= std::numeric_limits<int64_t>::max() / rhs,
        label,
        " size overflow");
    return lhs * rhs;
}

int64_t SelectOwnerReduceTileElems(
    int64_t world_size,
    int64_t experts_per_rank,
    int64_t core_num,
    int64_t ub_size_bytes) {
    const int64_t max_owners_per_core =
        (world_size + core_num - 1) / core_num;
    const int64_t balance_bytes = AlignUp(
        max_owners_per_core * kInt32Bytes, kUbAlignBytes);
    const int64_t auxiliary_bytes =
        kOwnerReduceTotalBytes + balance_bytes;
    TORCH_CHECK(
        auxiliary_bytes < ub_size_bytes,
        "planning owner-reduce auxiliary buffers exceed UB capacity");

    const int64_t row_budget_bytes = AlignDown(
        (ub_size_bytes - auxiliary_bytes) / world_size,
        kUbAlignBytes);
    TORCH_CHECK(
        row_budget_bytes >= kUbAlignBytes,
        "planning owner-reduce UB cannot hold one aligned expert tile for ",
        world_size,
        " ranks");

    return std::min({
        kOwnerReduceMaxExperts,
        experts_per_rank,
        row_budget_bytes / kInt32Bytes});
}

PlanningWorkspaceLayout MakePlanningWorkspaceLayout(
    int64_t num_tokens,
    int64_t num_topk,
    int64_t num_experts,
    int64_t world_size,
    int64_t core_num) {
    TORCH_CHECK(num_tokens > 0, "num_tokens must be positive");
    TORCH_CHECK(num_topk > 0, "num_topk must be positive");
    TORCH_CHECK(num_experts > 0, "num_experts must be positive");
    TORCH_CHECK(world_size > 0, "world_size must be positive");
    TORCH_CHECK(world_size <= kMaxPlanningRanks,
                "planning world_size must be at most ", kMaxPlanningRanks,
                ", got ", world_size);
    TORCH_CHECK(num_experts % world_size == 0,
                "num_experts must be divisible by world_size");
    TORCH_CHECK(core_num >= kMinPlanningCores && core_num <= kMaxPlanningCores,
                "planning core_num must be in [8, 56], got ", core_num);

    const int64_t route_count = CheckedMul(num_tokens, num_topk, "route count");
    const int64_t rank_experts = CheckedMul(world_size, num_experts, "rank-expert table");
    TORCH_CHECK(route_count <= std::numeric_limits<int32_t>::max(),
                "num_tokens * num_topk must fit int32 indexing");
    TORCH_CHECK(rank_experts <= std::numeric_limits<int32_t>::max(),
                "world_size * num_experts must fit int32 indexing");
    TORCH_CHECK(
        CheckedMul(world_size, route_count, "encoded dst range") <
            (int64_t{1} << 31),
        "world_size * num_tokens * num_topk must be less than 2^31");
    const int64_t epn = num_experts / world_size;
    const int64_t prefetch_scratch_elems =
        std::max(epn, kPrefetchSimtMaxThreads);
    const int64_t prefetch_layout_ub_bytes =
        AlignUp(
            CheckedMul(
                num_experts + epn,
                kInt32Bytes,
                "prefetch group-count row"),
            kUbAlignBytes) +
        AlignUp(
            CheckedMul(epn, kInt32Bytes, "prefetch selected-expert row"),
            kUbAlignBytes) +
        2 * AlignUp(
            CheckedMul(
                prefetch_scratch_elems,
                kInt32Bytes,
                "prefetch scratch row"),
            kUbAlignBytes);
    TORCH_CHECK(
        prefetch_layout_ub_bytes <= static_cast<int64_t>(kPlanningUbSizeBytes),
        "planning prefetch-layout UB workspace is too large: need ",
        prefetch_layout_ub_bytes,
        " bytes, capacity is ",
        kPlanningUbSizeBytes);
    const int64_t expert_row_bytes = AlignUp(
        CheckedMul(
            num_experts,
            kInt32Bytes,
            "dst ordinal expert row"),
        kUbAlignBytes);
    const int64_t ordinal_init_ub_bytes =
        expert_row_bytes +
        2 * AlignUp(kDstTileElems * kInt32Bytes, kUbAlignBytes);
    const int64_t dst_gm_simt_ub_bytes =
        expert_row_bytes + kDstSimtContextBytes +
        2 * AlignUp(kDstTileElems * kInt32Bytes, kUbAlignBytes);
    const int64_t route_histogram_ub_bytes =
        expert_row_bytes +
        AlignUp(kRouteHistogramTileElems * kInt32Bytes, kUbAlignBytes);
    const int64_t dst_ordinal_ub_bytes = std::max(
        route_histogram_ub_bytes,
        std::max(ordinal_init_ub_bytes, dst_gm_simt_ub_bytes));
    TORCH_CHECK(
        dst_ordinal_ub_bytes <= static_cast<int64_t>(kPlanningUbSizeBytes),
        "planning dst-ordinal UB workspace is too large: need ",
        dst_ordinal_ub_bytes,
        " bytes, capacity is ",
        kPlanningUbSizeBytes);
    const int64_t alloc_migration_ub_bytes =
        world_size * AlignUp(epn * kInt32Bytes, kUbAlignBytes) +
        AlignUp(world_size * kInt32Bytes, kUbAlignBytes);
    TORCH_CHECK(
        alloc_migration_ub_bytes <= static_cast<int64_t>(kPlanningUbSizeBytes),
        "planning alloc migration UB workspace is too large: need ",
        alloc_migration_ub_bytes,
        " bytes, capacity is ",
        kPlanningUbSizeBytes);
    (void)SelectOwnerReduceTileElems(
        world_size,
        epn,
        core_num,
        static_cast<int64_t>(kPlanningUbSizeBytes));
    PlanningWorkspaceLayout layout{};
    int64_t cursor = 0;
    auto add = [&](WorkspaceSlice& slice, int64_t size) {
        cursor = AlignUp(cursor, kAlignElems);
        slice = {cursor, size};
        TORCH_CHECK(cursor <= std::numeric_limits<int64_t>::max() - size,
                    "planning local workspace size overflow");
        cursor += size;
    };

    // Every region starts at a 32-byte-aligned int32 element offset. The
    // regions share one allocation because their lifetime is the full launch.
    add(layout.tpe_all, rank_experts);
    add(layout.tpe_prefix, num_experts);
    add(layout.balance, world_size);
    add(layout.z, CheckedMul(world_size, world_size, "z table"));
    add(layout.alloc, rank_experts);
    add(layout.alloc_cumsum, rank_experts);
    add(layout.expert_offsets, rank_experts);
    const int64_t core_expert_count_elems =
        CheckedMul(kMaxPlanningCores, num_experts, "core expert count table");
    const int64_t cursor_worker_scratch_elems = CheckedMul(
        kMaxPlanningCores,
        kCursorWorkerScratchRowElems,
        "core cursor worker scratch");
    TORCH_CHECK(
        core_expert_count_elems <=
            std::numeric_limits<int64_t>::max() - cursor_worker_scratch_elems,
        "core expert count workspace size overflow");
    // The tail stores one private 32-byte total per cursor worker.
    add(
        layout.core_expert_counts,
        core_expert_count_elems + cursor_worker_scratch_elems);
    layout.total_elems = AlignUp(cursor, kAlignElems);
    TORCH_CHECK(
        layout.total_elems <= std::numeric_limits<int32_t>::max(),
        "planning local workspace exceeds int32 device offsets: ",
        layout.total_elems,
        " elements");
    return layout;
}

void CheckNpuInt32(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
}

void CheckSameDevice(
    const torch::Tensor& tensor,
    const torch::Tensor& reference,
    const char* name) {
    TORCH_CHECK(tensor.device() == reference.device(),
                name, " must be on the same device as topk_idx");
}

torch::Tensor SliceWorkspace(
    const torch::Tensor& workspace,
    const WorkspaceSlice& slice) {
    return workspace.narrow(0, slice.offset, slice.size);
}

}  // namespace

namespace ascend_moonep::ops {

int64_t PlanningSymmetricWorkspaceBytes(
    int64_t num_experts,
    int64_t num_max_tokens_per_rank,
    int64_t world_size) {
    TORCH_CHECK(num_experts > 0, "num_experts must be positive");
    TORCH_CHECK(num_max_tokens_per_rank > 0, "num_max_tokens_per_rank must be positive");
    TORCH_CHECK(world_size > 0, "world_size must be positive");
    return CheckedMul(AlignUp(num_experts, kAlignElems), kInt32Bytes, "planning symmetric workspace");
}

int64_t PlanningLocalWorkspaceElements(
    int64_t num_tokens,
    int64_t num_topk,
    int64_t num_experts,
    int64_t world_size,
    int64_t core_num) {
    return MakePlanningWorkspaceLayout(
        num_tokens, num_topk, num_experts, world_size, core_num).total_elems;
}

void Planning(
    torch::Tensor topk_idx,
    torch::Tensor dst,
    torch::Tensor cu_seqlens,
    torch::Tensor experts_to_copy,
    torch::Tensor local_workspace,
    int64_t symmetric_workspace_addr,
    int64_t symmetric_workspace_bytes,
    int64_t num_tokens,
    int64_t num_valid_tokens,
    int64_t num_topk,
    int64_t num_experts,
    int64_t num_max_tokens_per_rank,
    int64_t num_prefetch_slots,
    int64_t core_num,
    int64_t rank,
    int64_t world_size,
    int64_t load_stats_barrier_mode,
    const c10::optional<torch::Tensor>& local_counts) {
    TORCH_CHECK(rank == ReadRuntimeState().rank, "rank does not match the active CANN-SHMEM PE");
    CheckNpuInt32(topk_idx, "topk_idx");
    CheckNpuInt32(dst, "dst");
    CheckNpuInt32(cu_seqlens, "cu_seqlens");
    CheckNpuInt32(experts_to_copy, "experts_to_copy");
    CheckNpuInt32(local_workspace, "local_workspace");
    for (const auto* entry : {
             &dst, &cu_seqlens, &experts_to_copy, &local_workspace}) {
        CheckSameDevice(*entry, topk_idx, "planning tensor");
    }

    TORCH_CHECK(num_tokens > 0, "num_tokens must be positive");
    TORCH_CHECK(num_valid_tokens >= 0 && num_valid_tokens <= num_tokens,
                "num_valid_tokens must be in [0, num_tokens] (0 plans all rows)");
    TORCH_CHECK(num_topk > 0, "num_topk must be positive");
    TORCH_CHECK(num_experts > 0, "num_experts must be positive");
    TORCH_CHECK(world_size > 0, "world_size must be positive");
    TORCH_CHECK(num_max_tokens_per_rank > 0,
                "num_max_tokens_per_rank must be positive");
    TORCH_CHECK(num_prefetch_slots > 0, "num_prefetch_slots must be positive");
    TORCH_CHECK(num_experts % world_size == 0,
                "num_experts must be divisible by world_size");
    TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, world_size)");
    TORCH_CHECK(num_prefetch_slots == num_experts / world_size,
                "planning requires num_prefetch_slots == num_experts / world_size");
    const int64_t route_count = CheckedMul(num_tokens, num_topk, "route count");
    for (const auto value : {
             num_tokens, num_topk, num_experts, num_max_tokens_per_rank,
             num_prefetch_slots, core_num, rank, world_size}) {
        TORCH_CHECK(
            value >= 0 &&
                value <= std::numeric_limits<int32_t>::max(),
            "planning dimensions must fit signed int32 device indices");
    }
    TORCH_CHECK(
        CheckedMul(world_size, num_max_tokens_per_rank, "encoded dst range") <
            (int64_t{1} << 31),
        "planning requires world_size * num_max_tokens_per_rank < 2^31");
    TORCH_CHECK(
        CheckedMul(world_size, num_experts, "rank-expert table") <=
            std::numeric_limits<int32_t>::max(),
        "planning requires world_size * num_experts to fit int32 indexing");
    TORCH_CHECK(num_max_tokens_per_rank >= route_count,
                "num_max_tokens_per_rank must be at least num_tokens * num_topk");
    TORCH_CHECK(topk_idx.numel() == route_count,
                "topk_idx numel must equal num_tokens * num_topk");
    TORCH_CHECK(dst.numel() == route_count, "dst shape mismatch");
    TORCH_CHECK(cu_seqlens.numel() == num_experts + num_prefetch_slots,
                "cu_seqlens shape mismatch");
    if (local_counts) {
        const auto& counts = *local_counts;
        CheckSameDevice(counts, topk_idx, "local_counts");
        TORCH_CHECK(counts.is_contiguous() && counts.scalar_type() == torch::kInt64 &&
                    counts.dim() == 1 &&
                    counts.size(0) == num_experts / world_size + num_prefetch_slots,
                    "local_counts must be contiguous int64 [local_experts + slots]");
    }
    TORCH_CHECK(experts_to_copy.numel() == world_size * num_prefetch_slots,
                "experts_to_copy shape mismatch");
    TORCH_CHECK(symmetric_workspace_addr != 0,
                "planning symmetric workspace address must not be zero");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(local_workspace.data_ptr()) % kUbAlignBytes == 0,
        "planning local workspace base must be 32-byte aligned");

    const auto layout = MakePlanningWorkspaceLayout(
        num_tokens, num_topk, num_experts, world_size, core_num);
    TORCH_CHECK(local_workspace.numel() >= layout.total_elems,
                "planning local workspace is too small: need ",
                layout.total_elems, " int32 elements, got ", local_workspace.numel());
    const int64_t required_symmetric_bytes = PlanningSymmetricWorkspaceBytes(
        num_experts, num_max_tokens_per_rank, world_size);
    TORCH_CHECK(symmetric_workspace_bytes >= required_symmetric_bytes,
                "planning symmetric workspace is too small: need ",
                required_symmetric_bytes, " bytes, got ", symmetric_workspace_bytes);

    PlanningTilingData tiling{};
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.world_size = static_cast<uint32_t>(world_size);
    tiling.num_tokens = static_cast<uint32_t>(num_tokens);
    tiling.num_valid_tokens = static_cast<uint32_t>(num_valid_tokens);
    tiling.num_topk = static_cast<uint32_t>(num_topk);
    tiling.num_experts = static_cast<uint32_t>(num_experts);
    tiling.num_max_tokens_per_rank = static_cast<uint32_t>(num_max_tokens_per_rank);
    tiling.num_prefetch_slots = static_cast<uint32_t>(num_prefetch_slots);
    tiling.block_dim = static_cast<uint32_t>(core_num);
    tiling.symmetric_tpe_offset = 0;
    tiling.owner_reduce_tile_elems = static_cast<uint32_t>(
        SelectOwnerReduceTileElems(
            world_size,
            num_experts / world_size,
            core_num,
            static_cast<int64_t>(kPlanningUbSizeBytes)));
    using BarrierMode = ascend_moonep::PlanningLoadStatsBarrierMode;
    TORCH_CHECK(load_stats_barrier_mode == static_cast<int64_t>(BarrierMode::kAuto) ||
                load_stats_barrier_mode == static_cast<int64_t>(BarrierMode::kPush) ||
                load_stats_barrier_mode == static_cast<int64_t>(BarrierMode::kPull),
                "Invalid MoonEP load stats barrier mode: ", load_stats_barrier_mode);
    tiling.load_stats_barrier_mode = static_cast<BarrierMode>(load_stats_barrier_mode);

    auto tpe_all = SliceWorkspace(local_workspace, layout.tpe_all);
    auto tpe_prefix = SliceWorkspace(local_workspace, layout.tpe_prefix);
    auto balance = SliceWorkspace(local_workspace, layout.balance);
    auto z = SliceWorkspace(local_workspace, layout.z);
    auto alloc = SliceWorkspace(local_workspace, layout.alloc);
    auto alloc_cumsum = SliceWorkspace(local_workspace, layout.alloc_cumsum);
    auto expert_offsets = SliceWorkspace(local_workspace, layout.expert_offsets);
    auto core_expert_counts = SliceWorkspace(local_workspace, layout.core_expert_counts);

    LaunchPlanningKernel(
        topk_idx,
        dst,
        cu_seqlens,
        experts_to_copy,
        tpe_all,
        tpe_prefix,
        balance,
        z,
        alloc,
        alloc_cumsum,
        expert_offsets,
        core_expert_counts,
        tiling,
        reinterpret_cast<void*>(static_cast<uintptr_t>(symmetric_workspace_addr)),
        symmetric_workspace_bytes,
        0,
        local_counts);
}

}  // namespace ascend_moonep::ops
