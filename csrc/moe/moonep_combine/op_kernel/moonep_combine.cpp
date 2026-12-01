// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_combine_impl.h"
#include "moonep_combine_tiling.h"

extern "C" __global__ __aicore__ void moonep_combine(
    GM_ADDR hidden_buf, GM_ADDR weight_buf, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR hidden_sk_out, GM_ADDR route_weights_sk_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepCombineTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineTiling, params, tiling);
    (void)workspace;
    moonep_combine_kernel(
        hidden_buf, weight_buf, dst, dup_groups, dup_loffs,
        dup_counts, hidden_sk_out, route_weights_sk_out, params.config);
}
