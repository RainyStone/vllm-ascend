#pragma once

#include <cstdint>

#include <torch/extension.h>

#include "ascend_moonep/kernels/types.h"

void SynchronizeCurrentNpuStream();

void LaunchMoonEPCombineKernel(
    torch::Tensor hidden_buf,
    torch::Tensor weight_buf,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_sk_out,
    torch::Tensor route_weights_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling);

void LaunchMoonEPDispatchKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    const ascend_moonep::MoonEPDispatchTilingData& tiling);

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
    uint64_t magic);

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
    uint64_t magic);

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
    uint64_t magic);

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
    const c10::optional<torch::Tensor>& local_counts);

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
    uint64_t invocation_magic);

void LaunchMoonEPCombineWeightedKernel(
    torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
    torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
    torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling);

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
    int64_t normalized_dst_bytes);
