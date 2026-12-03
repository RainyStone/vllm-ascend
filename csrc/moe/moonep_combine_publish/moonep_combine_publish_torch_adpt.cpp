// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace {
void CombinePublish(const at::Tensor& source, const std::optional<at::Tensor>& counts,
                    bool clear_tail, at::Tensor& destination)
{
    EXEC_NPU_CMD(aclnnMoonepCombinePublish, source, counts,
                 clear_tail, destination);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, library)
{
    library.def("moonep_combine_publish(Tensor source, Tensor? counts, bool clear_tail, Tensor(a!) destination) -> ()");
    library.impl("moonep_combine_publish", torch::kPrivateUse1, &CombinePublish);
}
