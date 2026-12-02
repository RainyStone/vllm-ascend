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

void HomeGmmBf16(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& counts,
                 at::IntArrayRef config, bool transposed, bool nz, at::Tensor& output)
{
    auto x_bytes = ByteView(x);
    auto w_bytes = ByteView(weight);
    auto y_bytes = ByteView(output);
    EXEC_NPU_CMD(aclnnMoonepHomeGmmBf16, x_bytes, w_bytes, counts, config, transposed, nz, y_bytes);
}

void HomeGmmMxfp4(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& weight_scale,
                  const at::Tensor& x_scale, const at::Tensor& counts, at::IntArrayRef config, at::Tensor& output)
{
    auto x_bytes = ByteView(x);
    auto w_bytes = ByteView(weight);
    auto ws_bytes = ByteView(weight_scale);
    auto xs_bytes = ByteView(x_scale);
    auto y_bytes = ByteView(output);
    EXEC_NPU_CMD(aclnnMoonepHomeGmmMxfp4, x_bytes, w_bytes, ws_bytes, xs_bytes, counts, config, y_bytes);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, library)
{
    library.def("moonep_combine_publish(Tensor source, Tensor? counts, bool clear_tail, Tensor(a!) destination) -> ()");
    library.impl("moonep_combine_publish", torch::kPrivateUse1, &CombinePublish);
    library.def("moonep_home_gmm_core_count() -> int", &HomeGmmCoreCount);
    library.def("moonep_home_gmm_bf16(Tensor x, Tensor weight, Tensor counts, int[] config, "
                "bool transposed, bool nz, Tensor(a!) output) -> ()");
    library.impl("moonep_home_gmm_bf16", torch::kPrivateUse1, &HomeGmmBf16);
    library.def("moonep_home_gmm_mxfp4(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale, "
                "Tensor counts, int[] config, Tensor(a!) output) -> ()");
    library.impl("moonep_home_gmm_mxfp4", torch::kPrivateUse1, &HomeGmmMxfp4);
}
