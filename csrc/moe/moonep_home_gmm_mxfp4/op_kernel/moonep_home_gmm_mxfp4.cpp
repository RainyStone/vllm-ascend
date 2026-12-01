// SPDX-License-Identifier: Apache-2.0
#include "home_gmm_impl.h"

extern "C" __global__ __aicore__ void moonep_home_gmm_mxfp4(GM_ADDR x, GM_ADDR weight, GM_ADDR weight_scale, GM_ADDR x_scale, GM_ADDR counts, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(RangeArgs);
    GET_TILING_DATA_WITH_STRUCT(RangeArgs, params, tiling);
    (void)workspace;
    home_gmm_mxfp4_kernel(x, weight, weight_scale, x_scale, counts, out, params);
}
