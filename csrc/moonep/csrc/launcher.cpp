#include "launcher.h"

#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "ascend_moonep/kernels/launch.h"
#include "csrc/common/check.h"

#if defined(VLLM_MOONEP_ACLNN)
#include <array>

#include "aclnn_buffer.h"
#include "../../aclnn_torch_adapter/op_api_common.h"
#endif

namespace {

aclrtStream GetCurrentAclStream() {
    return c10_npu::getCurrentNPUStream().stream();
}

uint8_t* BytePtr(void* ptr) {
    return static_cast<uint8_t*>(ptr);
}


}  // namespace

void SynchronizeCurrentNpuStream() {
    ASCEND_MOONEP_CHECK_ACL(aclrtSynchronizeStream(GetCurrentAclStream()));
}

void LaunchMoonEPCombineKernel(
    torch::Tensor hidden_buf,
    torch::Tensor weight_buf,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_sk_out,
    torch::Tensor route_weights_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling) {
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_weight_buf = ByteView(weight_buf);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_sk_out = ByteView(hidden_sk_out);
    auto buf_route_weights_sk_out = ByteView(route_weights_sk_out);
    const std::array<int64_t, 9> config = {
        tiling.rank, tiling.world_size, tiling.num_tokens, tiling.hidden,
        tiling.num_topk, tiling.block_dim, tiling.with_weight, tiling.reserved,
        tiling.num_valid_tokens
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepCombine,
        buf_hidden_buf, buf_weight_buf, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_sk_out, buf_route_weights_sk_out);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_combine_kernel_do(
        stream,
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(weight_buf.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_sk_out.data_ptr()),
        BytePtr(route_weights_sk_out.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPCombineTilingData*>(&tiling)));
#endif
}

void LaunchMoonEPDispatchKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    const ascend_moonep::MoonEPDispatchTilingData& tiling) {
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_sh = ByteView(hidden_sh);
    auto buf_route_weights = ByteView(route_weights);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_route_weights_buf = ByteView(route_weights_buf);
    const std::array<int64_t, 8> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepDispatch,
        buf_hidden_sh, buf_route_weights, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_buf, buf_route_weights_buf);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)));
#endif
}

void LaunchMoonEPDispatchUdmaKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_sh = ByteView(hidden_sh);
    auto buf_route_weights = ByteView(route_weights);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_route_weights_buf = ByteView(route_weights_buf);
    auto buf_sync_buffer = ByteView(sync_buffer);
    const std::array<int64_t, 9> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count,
        static_cast<int64_t>(magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepDispatchUdma,
        buf_hidden_sh, buf_route_weights, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_buf, buf_route_weights_buf, buf_sync_buffer);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#endif
}

void LaunchMoonEPMxfp8DispatchKernel(
    const torch::Tensor& input,
    const torch::Tensor& input_scales,
    const torch::Tensor& output,
    const torch::Tensor& output_scales,
    const torch::Tensor& row_bound,
    const c10::optional<torch::Tensor>& packed_input,
    const torch::Tensor& weights,
    const torch::Tensor& dst,
    const torch::Tensor& dup_groups,
    const torch::Tensor& dup_loffs,
    const torch::Tensor& dup_counts,
    const torch::Tensor& hidden_buf,
    const torch::Tensor& weights_buf,
    const torch::Tensor& sync_buffer,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(VLLM_MOONEP_ACLNN)
    const auto buf_dup_groups = ByteView(dup_groups);
    const auto buf_dup_loffs = ByteView(dup_loffs);
    const auto buf_dup_counts = ByteView(dup_counts);
    if (!packed_input) {
        auto buf_input = ByteView(input);
        auto buf_input_scales = ByteView(input_scales);
        auto buf_row_bound = ByteView(row_bound);
        auto buf_weights = ByteView(weights);
        auto buf_dst = ByteView(dst);
        auto buf_output = ByteView(output);
        auto buf_output_scales = ByteView(output_scales);
        auto buf_hidden_buf = ByteView(hidden_buf);
        auto buf_weights_buf = ByteView(weights_buf);
        const std::array<int64_t, 8> config = {
            tiling.S, tiling.H, tiling.K, tiling.R,
            tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count
        };
        at::IntArrayRef launch_config(config);
        EXEC_NPU_CMD(aclnnMoonepDispatchMxfp8,
            buf_input, buf_input_scales, buf_row_bound, buf_weights, buf_dst,
            buf_dup_groups, buf_dup_loffs, buf_dup_counts, launch_config, buf_output, buf_output_scales, buf_hidden_buf, buf_weights_buf);
        return;
    }
    auto buf_input = ByteView(input);
    auto buf_input_scales = ByteView(input_scales);
    auto buf_row_bound = ByteView(row_bound);
    auto buf_weights = ByteView(weights);
    auto buf_dst = ByteView(dst);
    auto buf_output = ByteView(output);
    auto buf_output_scales = ByteView(output_scales);
    auto buf_packed_input = ByteView(*packed_input);
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_weights_buf = ByteView(weights_buf);
    auto buf_sync_buffer = ByteView(sync_buffer);
    const std::array<int64_t, 9> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count,
        static_cast<int64_t>(magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepDispatchMxfp8Udma,
        buf_input, buf_input_scales, buf_row_bound, buf_weights, buf_dst,
        buf_dup_groups, buf_dup_loffs, buf_dup_counts, launch_config, buf_output, buf_output_scales, buf_packed_input, buf_hidden_buf,
        buf_weights_buf, buf_sync_buffer);
#else
    const auto stream = GetCurrentAclStream();
    auto* params = reinterpret_cast<uint8_t*>(
        const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling));
    auto* groups = dup_groups.defined() ? BytePtr(dup_groups.data_ptr()) : nullptr;
    auto* loffs = dup_loffs.defined() ? BytePtr(dup_loffs.data_ptr()) : nullptr;
    auto* counts = dup_counts.defined() ? BytePtr(dup_counts.data_ptr()) : nullptr;
    if (packed_input) {
        moonep_dispatch_mxfp8_udma_kernel_do(
            stream, BytePtr(input.data_ptr()), BytePtr(input_scales.data_ptr()),
            BytePtr(output.data_ptr()), BytePtr(output_scales.data_ptr()), BytePtr(row_bound.data_ptr()),
            BytePtr(packed_input->data_ptr()), BytePtr(weights.data_ptr()), BytePtr(dst.data_ptr()),
            groups, loffs, counts, BytePtr(hidden_buf.data_ptr()), BytePtr(weights_buf.data_ptr()), BytePtr(sync_buffer.data_ptr()),
            params, magic);
    } else {
        moonep_dispatch_mxfp8_mte_kernel_do(
            stream, BytePtr(input.data_ptr()), BytePtr(input_scales.data_ptr()),
            BytePtr(output.data_ptr()), BytePtr(output_scales.data_ptr()), BytePtr(row_bound.data_ptr()),
            BytePtr(weights.data_ptr()), BytePtr(dst.data_ptr()), groups, loffs, counts,
            BytePtr(hidden_buf.data_ptr()), BytePtr(weights_buf.data_ptr()), params);
    }
#endif
}

void LaunchMoonEPDispatchUdmaProfileKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    torch::Tensor profile_cycles,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_sh = ByteView(hidden_sh);
    auto buf_route_weights = ByteView(route_weights);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_route_weights_buf = ByteView(route_weights_buf);
    auto buf_sync_buffer = ByteView(sync_buffer);
    auto buf_profile_cycles = ByteView(profile_cycles);
    const std::array<int64_t, 9> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count,
        static_cast<int64_t>(magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepDispatchUdmaProfile,
        buf_hidden_sh, buf_route_weights, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_buf, buf_route_weights_buf, buf_sync_buffer,
        buf_profile_cycles);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_profile_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        BytePtr(profile_cycles.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#endif
}

void LaunchPlanningKernel(
    torch::Tensor topk_idx,
    torch::Tensor dst,
    torch::Tensor cu_seqlens,
    torch::Tensor experts_to_copy,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor tpe_all,
    torch::Tensor tpe_prefix,
    torch::Tensor balance,
    torch::Tensor z_tensor,
    torch::Tensor alloc_tensor,
    torch::Tensor alloc_cumsum,
    torch::Tensor expert_offsets,
    torch::Tensor core_expert_counts,
    torch::Tensor dup_workspace,
    torch::Tensor dup_key_workspace,
    const ascend_moonep::PlanningTilingData& tiling,
    void* symmetric_buffer,
    int64_t symmetric_buffer_bytes,
    uint64_t ffts_addr,
    const c10::optional<torch::Tensor>& local_counts) {
    TORCH_CHECK(symmetric_buffer != nullptr,
                "planning symmetric_buffer must not be null");
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_topk_idx = ByteView(topk_idx);
    auto buf_local_counts = local_counts ? ByteView(*local_counts) : at::Tensor{};
    auto buf_symmetric_buffer = ByteView(symmetric_buffer, symmetric_buffer_bytes);
    auto buf_dst = ByteView(dst);
    auto buf_cu_seqlens = ByteView(cu_seqlens);
    auto buf_experts_to_copy = ByteView(experts_to_copy);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_tpe_all = ByteView(tpe_all);
    auto buf_tpe_prefix = ByteView(tpe_prefix);
    auto buf_balance = ByteView(balance);
    auto buf_z_tensor = ByteView(z_tensor);
    auto buf_alloc_tensor = ByteView(alloc_tensor);
    auto buf_alloc_cumsum = ByteView(alloc_cumsum);
    auto buf_expert_offsets = ByteView(expert_offsets);
    auto buf_core_expert_counts = ByteView(core_expert_counts);
    auto buf_dup_workspace = ByteView(dup_workspace);
    auto buf_dup_key_workspace = ByteView(dup_key_workspace);
    const std::array<int64_t, 16> config = {
        tiling.rank, tiling.world_size, tiling.num_tokens, tiling.num_topk,
        tiling.num_experts, tiling.num_max_tokens_per_rank, tiling.num_prefetch_slots, tiling.block_dim,
        tiling.symmetric_tpe_offset, tiling.symmetric_dup_rank_counts_offset, tiling.source_dup_tokens_per_tile, tiling.owner_reduce_tile_elems,
        tiling.num_valid_tokens, tiling.skip_source_dup, static_cast<int64_t>(tiling.load_stats_barrier_mode), static_cast<int64_t>(ffts_addr)
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepPlanning,
        buf_topk_idx, buf_local_counts, launch_config, buf_symmetric_buffer, buf_dst,
        buf_cu_seqlens, buf_experts_to_copy, buf_dup_groups, buf_dup_loffs, buf_dup_counts,
        buf_tpe_all, buf_tpe_prefix, buf_balance, buf_z_tensor, buf_alloc_tensor,
        buf_alloc_cumsum, buf_expert_offsets, buf_core_expert_counts, buf_dup_workspace, buf_dup_key_workspace);
#else
    aclrtStream stream = GetCurrentAclStream();
    planning_kernel_with_local_counts_do(
        stream,
        BytePtr(topk_idx.data_ptr()),
        BytePtr(symmetric_buffer),
        BytePtr(dst.data_ptr()),
        BytePtr(cu_seqlens.data_ptr()),
        BytePtr(experts_to_copy.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(tpe_all.data_ptr()),
        BytePtr(tpe_prefix.data_ptr()),
        BytePtr(balance.data_ptr()),
        BytePtr(z_tensor.data_ptr()),
        BytePtr(alloc_tensor.data_ptr()),
        BytePtr(alloc_cumsum.data_ptr()),
        BytePtr(expert_offsets.data_ptr()),
        BytePtr(core_expert_counts.data_ptr()),
        BytePtr(dup_workspace.data_ptr()),
        BytePtr(dup_key_workspace.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::PlanningTilingData*>(&tiling)),
        ffts_addr,
        local_counts ? static_cast<uint8_t*>(local_counts->data_ptr()) : nullptr);
#endif
}

void LaunchMoonEPUdmaCombineKernel(
    torch::Tensor hidden_nvsh,
    torch::Tensor route_weights_nvs,
    torch::Tensor sync_buffer,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor output_sh,
    torch::Tensor output_sk,
    void* bandwidth_scratch,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
    void* local_workspace,
    int64_t local_workspace_bytes,
    uint64_t invocation_magic) {
    TORCH_CHECK(local_workspace != nullptr, "local_workspace must not be null");
    TORCH_CHECK(bandwidth_scratch != nullptr,
                "bandwidth_scratch must not be null");

#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_nvsh = ByteView(hidden_nvsh);
    auto buf_route_weights_nvs = ByteView(route_weights_nvs);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_output_sh = ByteView(output_sh);
    auto buf_output_sk = ByteView(output_sk);
    auto buf_sync_buffer = ByteView(sync_buffer);
    auto buf_local_workspace = ByteView(local_workspace, local_workspace_bytes);
    auto buf_bandwidth_scratch = ByteView(bandwidth_scratch, ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes);
    const std::array<int64_t, 8> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, static_cast<int64_t>(invocation_magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepCombineUdma,
        buf_hidden_nvsh, buf_route_weights_nvs, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_output_sh, buf_output_sk, buf_sync_buffer,
        buf_local_workspace, buf_bandwidth_scratch);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_udma_combine_kernel_do(
        stream,
        BytePtr(hidden_nvsh.data_ptr()),
        BytePtr(route_weights_nvs.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(output_sh.data_ptr()),
        BytePtr(output_sk.data_ptr()),
        BytePtr(local_workspace),
        BytePtr(bandwidth_scratch),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPUdmaCombineTilingData*>(&tiling)),
        invocation_magic);
#endif
}


void LaunchMoonEPCombineWeightedKernel(
    torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
    torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
    torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling) {
#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_buf = ByteView(hidden_buf);
    auto buf_source_topk_weights_sk = ByteView(source_topk_weights_sk);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_sk_out = ByteView(hidden_sk_out);
    const std::array<int64_t, 9> config = {
        tiling.rank, tiling.world_size, tiling.num_tokens, tiling.hidden,
        tiling.num_topk, tiling.block_dim, tiling.with_weight, tiling.reserved,
        tiling.num_valid_tokens
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepCombineWeighted,
        buf_hidden_buf, buf_source_topk_weights_sk, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_sk_out);
#else
    moonep_combine_weighted_kernel_do(
        GetCurrentAclStream(), BytePtr(hidden_buf.data_ptr()),
        BytePtr(source_topk_weights_sk.data_ptr()), BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()), BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()), BytePtr(hidden_sk_out.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPCombineTilingData*>(&tiling)));
#endif
}

void LaunchMoonEPUdmaWeightedCombineKernel(
    torch::Tensor hidden_nvsh,
    torch::Tensor route_weights_nvs,
    torch::Tensor sync_buffer,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor output_sh,
    torch::Tensor output_sk,
    void* bandwidth_scratch,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
    void* local_workspace,
    int64_t local_workspace_bytes,
    uint64_t invocation_magic,
    torch::Tensor source_topk_weights_sk,
    void* normalized_dst,
    int64_t normalized_dst_bytes) {
    TORCH_CHECK(local_workspace != nullptr, "local_workspace must not be null");
    TORCH_CHECK(bandwidth_scratch != nullptr,
                "bandwidth_scratch must not be null");

#if defined(VLLM_MOONEP_ACLNN)
    auto buf_hidden_nvsh = ByteView(hidden_nvsh);
    auto buf_route_weights_nvs = ByteView(route_weights_nvs);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_source_topk_weights_sk = ByteView(source_topk_weights_sk);
    auto buf_output_sh = ByteView(output_sh);
    auto buf_output_sk = ByteView(output_sk);
    auto buf_sync_buffer = ByteView(sync_buffer);
    auto buf_local_workspace = ByteView(local_workspace, local_workspace_bytes);
    auto buf_bandwidth_scratch = ByteView(bandwidth_scratch, ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes);
    auto buf_normalized_dst = ByteView(normalized_dst, normalized_dst_bytes);
    const std::array<int64_t, 8> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, static_cast<int64_t>(invocation_magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepCombineUdmaWeighted,
        buf_hidden_nvsh, buf_route_weights_nvs, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, buf_source_topk_weights_sk, launch_config, buf_output_sh, buf_output_sk,
        buf_sync_buffer, buf_local_workspace, buf_bandwidth_scratch, buf_normalized_dst);
#else
    aclrtStream stream = GetCurrentAclStream();
    moonep_udma_combine_weighted_kernel_do(
        stream,
        BytePtr(hidden_nvsh.data_ptr()),
        BytePtr(route_weights_nvs.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(output_sh.data_ptr()),
        BytePtr(output_sk.data_ptr()),
        BytePtr(local_workspace),
        BytePtr(bandwidth_scratch),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPUdmaCombineTilingData*>(&tiling)),
        invocation_magic,
        BytePtr(source_topk_weights_sk.data_ptr()),
        BytePtr(normalized_dst));
#endif
}
