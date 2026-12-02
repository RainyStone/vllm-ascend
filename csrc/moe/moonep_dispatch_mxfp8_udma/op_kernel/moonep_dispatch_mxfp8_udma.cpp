// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_dispatch_udma_impl.h"
#include "moonep_dispatch_mxfp8_udma_tiling.h"

extern "C" __global__ __aicore__ void moonep_dispatch_mxfp8_udma(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR row_bound, GM_ADDR weights,
    GM_ADDR dst, GM_ADDR dup_groups, GM_ADDR dup_loffs, GM_ADDR dup_counts,
    GM_ADDR output, GM_ADDR output_scales, GM_ADDR packed_input,
    GM_ADDR hidden_buf, GM_ADDR weights_buf, GM_ADDR sync_buffer, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchMxfp8UdmaTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchMxfp8UdmaTiling, params, tiling);
    (void)workspace;
    moonep_dispatch_mxfp8_udma_kernel(
        input, input_scales, output, output_scales, row_bound,
        packed_input, weights, dst, dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf,
        sync_buffer, params.config, params.extra);
}
