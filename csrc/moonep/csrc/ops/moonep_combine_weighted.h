#pragma once

#include <torch/extension.h>

namespace ascend_moonep::ops {

void MoonEPCombineWeighted(
    torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
    torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
    torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
    int64_t S, int64_t num_valid_tokens, int64_t H, int64_t K,
    int64_t R, int64_t rank);

}  // namespace ascend_moonep::ops
