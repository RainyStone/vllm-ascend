// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

void CombineWeighted(at::Tensor hidden_buf, at::Tensor weights, at::Tensor dst,
                     at::Tensor output,
                     int64_t tokens, int64_t valid_tokens, int64_t hidden, int64_t topk, int64_t ranks,
                     int64_t rank);

}  // namespace ascend_moonep::ops
