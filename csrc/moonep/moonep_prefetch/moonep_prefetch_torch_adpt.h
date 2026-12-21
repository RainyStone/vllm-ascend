// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

torch::Tensor LaunchPrefetch(
    torch::Tensor remote_expert,
    torch::Tensor prefetch_buffers,
    torch::Tensor experts_to_copy);

}  // namespace ascend_moonep::ops
