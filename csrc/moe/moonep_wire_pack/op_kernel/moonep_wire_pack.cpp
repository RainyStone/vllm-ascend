// SPDX-License-Identifier: Apache-2.0
#include "moonep_wire_impl.h"

extern "C" __global__ __aicore__ void moonep_wire_pack(
    GM_ADDR activation, GM_ADDR scale, GM_ADDR wire, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepWireTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepWireTiling, args, tiling);
    (void)workspace;
    RunMxfp8Wire<true>(activation, scale, wire, args);
}
