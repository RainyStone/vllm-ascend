// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "moonep_dispatch_udma_impl.h"
#include "moonep_dispatch_udma_profile_tiling.h"

extern "C" __global__ __aicore__ void moonep_dispatch_udma_profile(
    GM_ADDR hidden, GM_ADDR route_weights, GM_ADDR dst, GM_ADDR dup_groups,
    GM_ADDR dup_loffs, GM_ADDR dup_counts, GM_ADDR hidden_buf, GM_ADDR weights_buf,
    GM_ADDR sync_buffer, GM_ADDR profile_cycles, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchUdmaProfileTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchUdmaProfileTiling, params, tiling);
    (void)workspace;
    moonep_dispatch_udma_profile_kernel(
        hidden, route_weights, dst, dup_groups, dup_loffs,
        dup_counts, hidden_buf, weights_buf, sync_buffer, profile_cycles,
        params.config, params.extra);
}
