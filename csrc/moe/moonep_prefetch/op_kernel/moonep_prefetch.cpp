// SPDX-License-Identifier: Apache-2.0
#define MOONEP_OPP_KERNEL
#include "prefetch_mte_impl.h"
#include "prefetch_udma_impl.h"
#include "moonep_prefetch_tiling.h"

extern "C" __global__ __aicore__ void moonep_prefetch(
    GM_ADDR remote_expert, GM_ADDR experts_to_copy, GM_ADDR prefetch_buffers, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepPrefetchTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepPrefetchTiling, args, tiling);
    (void)workspace;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (args.use_udma != 0) {
        prefetch_weight_kernel_udma(remote_expert, prefetch_buffers, experts_to_copy, args.experts,
                                    args.hidden, args.projection, args.slots, args.prefetch_qp);
        return;
    }
#endif
    prefetch_weight_kernel(remote_expert, prefetch_buffers, experts_to_copy,
                           args.experts, args.hidden, args.projection, args.slots);
}
