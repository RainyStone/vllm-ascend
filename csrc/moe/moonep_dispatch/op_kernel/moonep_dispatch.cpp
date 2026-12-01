// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_dispatch_impl.h"
#include "moonep_dispatch_tiling.h"

extern "C" __global__ __aicore__ void moonep_dispatch(
    GM_ADDR hidden_sh, GM_ADDR route_weights, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR hidden_buf, GM_ADDR route_weights_buf,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchTiling, params, tiling);
    (void)workspace;
    moonep_dispatch_kernel(
        hidden_sh, route_weights, dst, dup_groups, dup_loffs,
        dup_counts, hidden_buf, route_weights_buf, params.config);
}
