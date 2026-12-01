// SPDX-License-Identifier: Apache-2.0
#include "home_gmm_impl.h"

extern "C" __global__ __aicore__ void moonep_home_gmm_bf16(GM_ADDR x, GM_ADDR weight, GM_ADDR counts, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    REGISTER_TILING_DEFAULT(MoonepHomeGmmBf16Tiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepHomeGmmBf16Tiling, params, tiling);
    (void)workspace;
    if (params.plan.nz != 0) {
        if (params.plan.transposed != 0) {
            home_gmm_bf16_kernel<CubeFormat::NZ, true>(x, weight, counts, out, params.range, params.plan);
        } else {
            home_gmm_bf16_kernel<CubeFormat::NZ, false>(x, weight, counts, out, params.range, params.plan);
        }
    } else if (params.plan.transposed != 0) {
        home_gmm_bf16_kernel<CubeFormat::ND, true>(x, weight, counts, out, params.range, params.plan);
    } else {
        home_gmm_bf16_kernel<CubeFormat::ND, false>(x, weight, counts, out, params.range, params.plan);
    }
}
