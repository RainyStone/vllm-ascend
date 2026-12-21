// SPDX-License-Identifier: Apache-2.0
#include "moonep_combine_weighted_tiling.h"
#include "moonep_combine_weighted_impl.h"

extern "C" __global__ __aicore__ void moonep_combine_weighted(
    GM_ADDR hidden_buf, GM_ADDR source_topk_weights_sk, GM_ADDR dst, GM_ADDR output_sh, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    REGISTER_TILING_DEFAULT(MoonepCombineWeightedTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombineWeightedTiling, params, tiling);
    moonep_combine_weighted_kernel(
        hidden_buf, source_topk_weights_sk, dst, output_sh, params.config);
}
