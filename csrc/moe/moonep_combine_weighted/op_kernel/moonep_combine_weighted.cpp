// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_combine_weighted_impl.h"
#include "moonep_combine_weighted_tiling.h"

extern "C" __global__ __aicore__ void moonep_combine_weighted(
    GM_ADDR hidden_buf, GM_ADDR source_topk_weights_sk, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR hidden_sk_out, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepCombineWeightedTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineWeightedTiling, params, tiling);
    (void)workspace;
    moonep_combine_weighted_kernel(
        hidden_buf, source_topk_weights_sk, dst, dup_groups, dup_loffs,
        dup_counts, hidden_sk_out, params.config);
}
