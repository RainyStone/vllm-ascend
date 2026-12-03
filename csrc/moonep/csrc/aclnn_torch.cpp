// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include "aclnn_buffer.h"
#include "ops/moonep_combine_weighted.h"
#include "ops/moonep_combine_udma_weighted.h"
#include "ops/moonep_dispatch.h"
#include "ops/planning.h"
#include "ops/prefetch.h"
#include "shmem.h"

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace {
void CombinePublish(const at::Tensor& source, const std::optional<at::Tensor>& counts,
                    bool clear_tail, at::Tensor& destination)
{
    EXEC_NPU_CMD(aclnnMoonepCombinePublish, source, counts,
                 clear_tail, destination);
}
int64_t HomeGmmCoreCount()
{
    int32_t device = 0;
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0,
        "Cannot query active NPU Cube cores");
    return cores;
}

void HomeGmm(const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& weight_scale,
             const std::optional<at::Tensor>& x_scale, const at::Tensor& counts, at::IntArrayRef config,
             bool transposed, bool nz, at::Tensor& output)
{
    const bool mxfp4 = x.scalar_type() == at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(mxfp4 || x.scalar_type() == at::ScalarType::BFloat16,
                "Home GMM requires BF16 or FP8 E4M3FN activations");
    TORCH_CHECK(weight_scale.has_value() == mxfp4 && x_scale.has_value() == mxfp4,
                "Home GMM requires both scales for FP8 activations and no scales for BF16");
    auto w_bytes = ByteView(weight);
    auto ws_bytes = weight_scale ? ByteView(*weight_scale) : at::Tensor{};
    auto xs_bytes = x_scale ? ByteView(*x_scale) : at::Tensor{};
    auto y_bytes = ByteView(output);
    EXEC_NPU_CMD(aclnnMoonepHomeGmm, x, w_bytes, ws_bytes, xs_bytes, counts, config, transposed, nz, y_bytes);
}

int64_t CombineWorkspaceBytes(int64_t tokens, int64_t hidden, int64_t topk, int64_t ranks)
{
    return ascend_moonep::ops::GetUdmaCombineWorkspaceLayout(tokens, hidden, topk, ranks).total_bytes;
}

void CombineWeighted(at::Tensor hidden_buf, at::Tensor weights, at::Tensor dst,
                     at::Tensor dup_groups, at::Tensor dup_loffs, at::Tensor dup_counts, at::Tensor output,
                     int64_t tokens, int64_t valid_tokens, int64_t hidden, int64_t topk, int64_t ranks,
                     int64_t rank, const std::optional<at::Tensor>& sync, const std::optional<at::Tensor>& scratch)
{
    TORCH_CHECK(rank == aclshmem_my_pe(), "rank does not match the active CANN-SHMEM PE");
    TORCH_CHECK(sync.has_value() == scratch.has_value(), "UDMA Combine requires both sync and scratch buffers");
    if (sync) {
        TORCH_CHECK(ranks == aclshmem_n_pes(), "UDMA weighted combine world size does not match SHMEM");
        const auto layout = ascend_moonep::ops::GetUdmaCombineWorkspaceLayout(tokens, hidden, topk, ranks);
        ascend_moonep::ops::MoonEPUdmaCombineWeighted(hidden_buf, weights, *sync, dst, dup_groups, dup_loffs,
            dup_counts, output, tokens, valid_tokens, hidden, topk, ranks, rank, *scratch, layout);
    } else {
        ascend_moonep::ops::MoonEPCombineWeighted(hidden_buf, weights, dst, dup_groups, dup_loffs,
            dup_counts, output, tokens, valid_tokens, hidden, topk, ranks, rank);
    }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, library)
{
    using namespace ascend_moonep::ops;
    library.def("moonep_planning_local_workspace_elements(int tokens, int topk, int experts, int ranks, int cores) -> int",
                &PlanningLocalWorkspaceElements);
    library.def("moonep_planning_symmetric_workspace_bytes(int experts, int routes, int ranks) -> int",
                &PlanningSymmetricWorkspaceBytes);
    library.def("moonep_planning_skips_source_dup() -> bool", &PlanningSkipsSourceDup);
    library.def("moonep_combine_workspace_bytes(int tokens, int hidden, int topk, int ranks) -> int",
                &CombineWorkspaceBytes);

    library.def("moonep_planning(Tensor topk_idx, Tensor(a!) dst, Tensor(b!) cu_seqlens, Tensor(c!) experts_to_copy, "
                "Tensor(d!) dup_groups, Tensor(e!) dup_loffs, Tensor(f!) dup_counts, Tensor(g!) local_workspace, "
                "int symmetric_workspace_addr, int symmetric_workspace_bytes, int tokens, int valid_tokens, int topk, "
                "int experts, int max_routes, int slots, int cores, int rank, int ranks, bool use_udma, "
                "Tensor(h!)? local_counts=None) -> ()");
    library.impl("moonep_planning", torch::kPrivateUse1, &Planning);

    library.def("moonep_dispatch(Tensor input, Tensor? weights, Tensor dst, Tensor dup_groups, Tensor dup_loffs, "
                "Tensor dup_counts, Tensor(a!) hidden_buf, Tensor(b!)? weights_buf, Tensor(c!) sync, "
                "int tokens, int valid_tokens, int hidden, int topk, int ranks, int rank, bool use_udma) -> ()");
    library.impl("moonep_dispatch", torch::kPrivateUse1, &MoonEPDispatch);
    library.def("moonep_dispatch.mxfp8(Tensor input, Tensor scales, Tensor(a!) output, Tensor(b!) output_scales, "
                "Tensor row_bound, Tensor(c!)? packed_input, Tensor? weights, Tensor dst, Tensor dup_groups, "
                "Tensor dup_loffs, Tensor dup_counts, Tensor(d!) hidden_buf, Tensor(e!)? weights_buf, Tensor(f!) sync, "
                "int tokens, int valid_tokens, int topk, int ranks, int rank, bool use_udma) -> ()");
    library.impl("moonep_dispatch.mxfp8", torch::kPrivateUse1, &MoonEPMxfp8Dispatch);

    library.def("moonep_prefetch(Tensor home, Tensor(a!) slots, Tensor experts_to_copy, bool use_udma) -> Tensor(a!)");
    library.impl("moonep_prefetch", torch::kPrivateUse1, &LaunchPrefetch);
    library.def("moonep_combine_weighted(Tensor hidden_buf, Tensor weights, Tensor dst, Tensor dup_groups, "
                "Tensor dup_loffs, Tensor dup_counts, Tensor(a!) output, int tokens, int valid_tokens, int hidden, "
                "int topk, int ranks, int rank, Tensor(b!)? sync=None, Tensor(c!)? scratch=None) -> ()");
    library.impl("moonep_combine_weighted", torch::kPrivateUse1, &CombineWeighted);

    library.def("moonep_combine_publish(Tensor source, Tensor? counts, bool clear_tail, Tensor(a!) destination) -> ()");
    library.impl("moonep_combine_publish", torch::kPrivateUse1, &CombinePublish);
    library.def("moonep_home_gmm_core_count() -> int", &HomeGmmCoreCount);
    library.def("moonep_home_gmm(Tensor x, Tensor weight, Tensor? weight_scale, Tensor? x_scale, "
                "Tensor counts, int[] config, bool transposed, bool nz, Tensor(a!) output) -> ()");
    library.impl("moonep_home_gmm", torch::kPrivateUse1, &HomeGmm);
}
