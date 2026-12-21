// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "moonep_dispatch_tiling.h"

#include "moonep_dispatch_impl.h"

extern "C" __global__ __aicore__ void moonep_dispatch(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR row_bound, GM_ADDR weights,
    GM_ADDR dst, GM_ADDR output, GM_ADDR output_scales,
    GM_ADDR hidden_buf, GM_ADDR weights_buf, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepDispatchTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepDispatchTiling, params, tiling);
    (void)workspace;
#if ORIG_DTYPE_INPUT == DT_FLOAT8_E4M3FN
    moonep_dispatch_mxfp8_mte_kernel(
        input, input_scales, output, output_scales, row_bound,
        weights, dst, hidden_buf, weights_buf, params.config);
#else
    moonep_dispatch_kernel(
        input, weights, dst, hidden_buf, weights_buf, params.config);
#endif
}
