// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include "aclnn_buffer.h"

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
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, library)
{
    library.def("moonep_combine_publish(Tensor source, Tensor? counts, bool clear_tail, Tensor(a!) destination) -> ()");
    library.impl("moonep_combine_publish", torch::kPrivateUse1, &CombinePublish);
    library.def("moonep_home_gmm_core_count() -> int", &HomeGmmCoreCount);
    library.def("moonep_home_gmm(Tensor x, Tensor weight, Tensor? weight_scale, Tensor? x_scale, "
                "Tensor counts, int[] config, bool transposed, bool nz, Tensor(a!) output) -> ()");
    library.impl("moonep_home_gmm", torch::kPrivateUse1, &HomeGmm);
}
