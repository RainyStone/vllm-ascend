// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_dispatch_impl.h"
#include "moonep_dispatch_mxfp8_tiling.h"

extern "C" __global__ __aicore__ void moonep_dispatch_mxfp8(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR row_bound, GM_ADDR weights,
    GM_ADDR dst, GM_ADDR dup_groups, GM_ADDR dup_loffs, GM_ADDR dup_counts,
    GM_ADDR output, GM_ADDR output_scales, GM_ADDR hidden_buf,
    GM_ADDR weights_buf, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchMxfp8Tiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchMxfp8Tiling, params, tiling);
    (void)workspace;
    moonep_dispatch_mxfp8_mte_kernel(
        input, input_scales, output, output_scales, row_bound,
        weights, dst, dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf, params.config);
}
