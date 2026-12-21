// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

void GroupedMatmulOut(const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& weight_scale,
                      const std::optional<at::Tensor>& x_scale, const std::optional<at::Tensor>& bias,
                      const at::Tensor& counts, at::Tensor& out);

}  // namespace ascend_moonep::ops
