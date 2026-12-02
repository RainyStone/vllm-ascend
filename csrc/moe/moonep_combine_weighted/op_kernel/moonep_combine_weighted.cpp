// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_combine_weighted_tiling.h"
#include "moonep_combine_weighted_impl.h"
#include "moonep_combine_udma_weighted_impl.h"

extern "C" __global__ __aicore__ void moonep_combine_weighted(
    GM_ADDR hidden_buf, GM_ADDR source_topk_weights_sk, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR output_sh, GM_ADDR sync_buffer,
    GM_ADDR local_workspace, GM_ADDR bandwidth_scratch, GM_ADDR normalized_dst, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
#if ORIG_DTYPE_HIDDEN_BUF == DT_BF16
    (void)sync_buffer;
    (void)local_workspace;
    (void)bandwidth_scratch;
    (void)normalized_dst;
    REGISTER_TILING_DEFAULT(MoonepCombineWeightedTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineWeightedTiling, params, tiling);
    moonep_combine_weighted_kernel(
        hidden_buf, source_topk_weights_sk, dst, dup_groups,
        dup_loffs, dup_counts, output_sh, params.config);
#else
    REGISTER_TILING_DEFAULT(MoonepCombineUdmaWeightedTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineUdmaWeightedTiling, params, tiling);
    // Weighted UDMA uses source-rank coefficients. The old gather-weights
    // arguments are unused in this specialization.
    moonep_udma_combine_weighted_kernel(
        hidden_buf, hidden_buf, dst, dup_groups, dup_loffs, dup_counts,
        output_sh, output_sh, sync_buffer, local_workspace, bandwidth_scratch,
        params.config, params.invocation_magic, source_topk_weights_sk, normalized_dst);
#endif
}
