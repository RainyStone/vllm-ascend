// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_combine_udma_weighted_impl.h"
#include "moonep_combine_udma_weighted_tiling.h"

extern "C" __global__ __aicore__ void moonep_combine_udma_weighted(
    GM_ADDR hidden_buf, GM_ADDR route_weights, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR source_topk_weights, GM_ADDR output_sh,
    GM_ADDR output_sk, GM_ADDR sync_buffer, GM_ADDR local_workspace, GM_ADDR bandwidth_scratch,
    GM_ADDR normalized_dst, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepCombineUdmaWeightedTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineUdmaWeightedTiling, params, tiling);
    (void)workspace;
    moonep_udma_combine_weighted_kernel(
        hidden_buf, route_weights, dst, dup_groups, dup_loffs,
        dup_counts, output_sh, output_sk, sync_buffer, local_workspace,
        bandwidth_scratch, params.config, params.extra, source_topk_weights, normalized_dst);
}
