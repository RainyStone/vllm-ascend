// SPDX-License-Identifier: Apache-2.0
#include "planning_impl.h"
#include "moonep_planning_tiling.h"

extern "C" __global__ __aicore__ void moonep_planning(
    GM_ADDR topk_idx, GM_ADDR local_counts, GM_ADDR symmetric_buffer, GM_ADDR dst,
    GM_ADDR cu_seqlens, GM_ADDR experts_to_copy, GM_ADDR tpe_all, GM_ADDR tpe_prefix, GM_ADDR balance,
    GM_ADDR z_tensor, GM_ADDR alloc_tensor, GM_ADDR alloc_cumsum, GM_ADDR expert_offsets,
    GM_ADDR core_expert_counts, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepPlanningTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepPlanningTiling, params, tiling);
    (void)workspace;
    planning_kernel(
        topk_idx, symmetric_buffer, dst, cu_seqlens, experts_to_copy,
        tpe_all, tpe_prefix,
        balance, z_tensor, alloc_tensor, alloc_cumsum, expert_offsets,
        core_expert_counts, params.config, params.extra,
        local_counts);
}
