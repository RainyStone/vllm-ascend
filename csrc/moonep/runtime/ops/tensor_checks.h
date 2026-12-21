#pragma once

#include <cstdint>
#include <torch/extension.h>

namespace ascend_moonep::ops {

inline void CheckNpu(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
}

inline void CheckNpuContiguous(const torch::Tensor& tensor, const char* name) {
    CheckNpu(tensor, name);
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline void CheckRoutingTableShapes(
    const torch::Tensor& dst,
    int64_t route_capacity) {
    TORCH_CHECK(dst.scalar_type() == torch::kInt32, "dst must be int32");
    TORCH_CHECK(dst.dim() == 1 && dst.size(0) == route_capacity,
                "dst must be int32 [S*K]");
}

}  // namespace ascend_moonep::ops
