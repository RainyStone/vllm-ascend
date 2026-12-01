#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>

#include <torch/custom_class.h>
#include <torch/extension.h>
#include <torch/script.h>

#include "shmem.h"

#include "csrc/launcher.h"
#include "csrc/ops/moonep_combine.h"
#include "csrc/ops/moonep_combine_udma.h"
#include "csrc/ops/moonep_dispatch.h"
#include "csrc/ops/planning.h"
#include "csrc/ops/prefetch.h"
#include "csrc/shmem_instance.h"

namespace ascend_moonep::torch_classes {
namespace {

std::size_t MoonEPUdmaCombineWorkspaceBytes(
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R,
    bool apply_source_weights = false) {
    TORCH_CHECK(S > 0 && H > 0 && K > 0 && R > 0,
                "MoonEP UDMA combine workspace requires S/H/K/R > 0");
    const auto s = static_cast<uint64_t>(S);
    const auto h = static_cast<uint64_t>(H);
    const auto k = static_cast<uint64_t>(K);
    TORCH_CHECK(s <= std::numeric_limits<uint64_t>::max() / k,
                "MoonEP UDMA combine S*K overflows uint64_t");
    const uint64_t slots = s * k;
    TORCH_CHECK(slots <= std::numeric_limits<uint64_t>::max() / h / sizeof(c10::BFloat16),
                "MoonEP UDMA combine hidden workspace size overflows uint64_t");
    const uint64_t hidden_bytes = slots * h * sizeof(c10::BFloat16);
    const uint64_t weight_regions = apply_source_weights ? 1U : static_cast<uint64_t>(R);
    TORCH_CHECK(
        slots <= std::numeric_limits<uint64_t>::max() /
            weight_regions / sizeof(float),
        "MoonEP UDMA combine weight workspace size overflows uint64_t");
    const uint64_t weight_bytes = weight_regions * slots * sizeof(float);
    TORCH_CHECK(
        hidden_bytes <=
            std::numeric_limits<uint64_t>::max() - weight_bytes,
        "MoonEP UDMA combine gathered hidden workspace size overflows uint64_t");
    const uint64_t alignment =
        ascend_moonep::kMoonEPUdmaCombineBandwidthScratchAlign;
    TORCH_CHECK(
        hidden_bytes + weight_bytes <=
            std::numeric_limits<uint64_t>::max() - (alignment - 1),
        "MoonEP UDMA combine workspace alignment overflows uint64_t");
    uint64_t bytes =
        (hidden_bytes + weight_bytes + alignment - 1) & ~(alignment - 1);
    TORCH_CHECK(
        bytes <= std::numeric_limits<uint64_t>::max() -
            ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes,
        "MoonEP UDMA combine bandwidth scratch size overflows uint64_t");
    bytes += ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes;
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "MoonEP UDMA combine workspace size overflows int64_t");
    return static_cast<std::size_t>(bytes);
}

}  // namespace

class PrefetchWeight : public torch::jit::CustomClassHolder {
public:
    explicit PrefetchWeight(int64_t /*local_mem_size*/) {}

    void destroy() {}

    torch::Tensor compute(
        torch::Tensor remote_expert,
        torch::Tensor prefetch_buffers,
        torch::Tensor experts_to_copy,
        int64_t num_experts,
        int64_t num_sms,
        int64_t instance_id,
        bool use_udma) {
        TORCH_CHECK(num_experts == remote_expert.size(0),
                    "num_experts must equal remote_expert.shape[0]");
        return ascend_moonep::ops::LaunchPrefetch(
            remote_expert,
            prefetch_buffers,
            experts_to_copy,
            num_sms,
            instance_id,
            use_udma);
    }
};


class Planning : public torch::jit::CustomClassHolder {
public:
    Planning() = default;

    bool skips_source_deduplication() const {
        return ascend_moonep::ops::PlanningSkipsSourceDup();
    }

    int64_t symmetric_workspace_bytes(
        int64_t num_experts,
        int64_t num_max_tokens_per_rank,
        int64_t world_size) const {
        return ascend_moonep::ops::PlanningSymmetricWorkspaceBytes(
            num_experts,
            num_max_tokens_per_rank,
            world_size);
    }

    int64_t local_workspace_elements(
        int64_t num_tokens,
        int64_t num_topk,
        int64_t num_experts,
        int64_t world_size,
        int64_t core_num) const {
        return ascend_moonep::ops::PlanningLocalWorkspaceElements(
            num_tokens,
            num_topk,
            num_experts,
            world_size,
            core_num);
    }

    void compute(
        torch::Tensor topk_idx,
        torch::Tensor dst,
        torch::Tensor cu_seqlens,
        torch::Tensor experts_to_copy,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor local_workspace,
        int64_t symmetric_workspace_addr,
        int64_t symmetric_workspace_bytes,
        int64_t num_tokens,
        int64_t num_valid_tokens,
        int64_t num_topk,
        int64_t num_experts,
        int64_t num_max_tokens_per_rank,
        int64_t num_prefetch_slots,
        int64_t core_num,
        int64_t rank,
        int64_t world_size,
        bool use_udma,
        c10::optional<torch::Tensor> local_counts) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::Planning(
            topk_idx,
            dst,
            cu_seqlens,
            experts_to_copy,
            dup_groups,
            dup_loffs,
            dup_counts,
            local_workspace,
            symmetric_workspace_addr,
            symmetric_workspace_bytes,
            num_tokens,
            num_valid_tokens,
            num_topk,
            num_experts,
            num_max_tokens_per_rank,
            num_prefetch_slots,
            core_num,
            rank,
            world_size,
            use_udma,
            local_counts);
    }
};

class Dispatch : public torch::jit::CustomClassHolder {
public:
    Dispatch() = default;

    void compute(
        torch::Tensor hidden_sh,
        c10::optional<torch::Tensor> route_weights,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> route_weights_buf,
        torch::Tensor sync_buffer,
        int64_t num_tokens,
        int64_t num_valid_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPDispatch(
            hidden_sh,
            route_weights,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_buf,
            route_weights_buf,
            sync_buffer,
            num_tokens,
            num_valid_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma);
    }

    void compute_mxfp8(
        const torch::Tensor& input,
        const torch::Tensor& input_scales,
        const torch::Tensor& output,
        const torch::Tensor& output_scales,
        const torch::Tensor& row_bound,
        const c10::optional<torch::Tensor>& packed_input,
        const c10::optional<torch::Tensor>& route_weights,
        const torch::Tensor& dst,
        const torch::Tensor& dup_groups,
        const torch::Tensor& dup_loffs,
        const torch::Tensor& dup_counts,
        const torch::Tensor& hidden_buf,
        const c10::optional<torch::Tensor>& route_weights_buf,
        const torch::Tensor& sync_buffer,
        int64_t S,
        int64_t num_valid_tokens,
        int64_t K,
        int64_t R,
        int64_t rank,
        bool use_udma) {
        TORCH_CHECK(rank == aclshmem_my_pe(), "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPMxfp8Dispatch(
            input, input_scales, output, output_scales, row_bound, packed_input, route_weights,
            dst, dup_groups, dup_loffs, dup_counts, hidden_buf, route_weights_buf, sync_buffer,
            S, num_valid_tokens, K, R, rank, use_udma);
    }

    void compute_profile(
        torch::Tensor hidden_sh,
        c10::optional<torch::Tensor> route_weights,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> route_weights_buf,
        torch::Tensor sync_buffer,
        torch::Tensor profile_cycles,
        int64_t num_tokens,
        int64_t num_valid_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPDispatchProfile(
            hidden_sh,
            route_weights,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_buf,
            route_weights_buf,
            sync_buffer,
            profile_cycles,
            num_tokens,
            num_valid_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma);
    }
};

class Combine : public torch::jit::CustomClassHolder {
public:
    Combine() = default;

    void compute(
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> weight_buf,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_sk_out,
        c10::optional<torch::Tensor> route_weights_sk_out,
        int64_t num_tokens,
        int64_t num_valid_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPCombine(
            hidden_buf,
            weight_buf,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_sk_out,
            route_weights_sk_out,
            num_tokens,
            num_valid_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma);
    }

    void compute_weighted(
        torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
        torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
        torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
        int64_t num_tokens, int64_t num_valid_tokens, int64_t hidden_size,
        int64_t num_topk, int64_t world_size, int64_t rank) {
        TORCH_CHECK(rank == aclshmem_my_pe(),
                    "rank does not match active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPCombineWeighted(hidden_buf,
            source_topk_weights_sk, dst, dup_groups, dup_loffs, dup_counts,
            hidden_sk_out, num_tokens, num_valid_tokens, hidden_size,
            num_topk, world_size, rank);
    }

};

// Buffer-facing UDMA combine. Inputs are symmetric; gather scratch is an
// ordinary rank-local NPU tensor cached by this class instance.
class CombineUrma : public torch::jit::CustomClassHolder {
public:
    CombineUrma() = default;

    ~CombineUrma() override {
        try {
            destroy();
        } catch (...) {
        }
    }

    void destroy() {
        if (local_workspace_.defined()) {
            SynchronizeCurrentNpuStream();
            local_workspace_ = torch::Tensor();
        }
    }

    void compute(
        torch::Tensor hidden_nvsh,
        c10::optional<torch::Tensor> route_weights_nvs,
        torch::Tensor sync_buffer,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor output_sh,
        c10::optional<torch::Tensor> output_sk,
        int64_t S,
        int64_t num_valid_tokens,
        int64_t H,
        int64_t K,
        int64_t R,
        int64_t rank) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        TORCH_CHECK(
            R == aclshmem_n_pes(),
            "world size does not match the active CANN-SHMEM runtime");
        const std::size_t workspace_bytes =
            MoonEPUdmaCombineWorkspaceBytes(S, H, K, R);
        EnsureLocalWorkspace(hidden_nvsh, workspace_bytes);

        ascend_moonep::ops::MoonEPUdmaCombine(
            hidden_nvsh,
            route_weights_nvs,
            sync_buffer,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            output_sh,
            output_sk,
            S,
            num_valid_tokens,
            H,
            K,
            R,
            rank,
            local_workspace_);
    }

    void compute_weighted(
        torch::Tensor hidden_nvsh, torch::Tensor source_topk_weights_sk,
        torch::Tensor sync_buffer, torch::Tensor dst, torch::Tensor dup_groups,
        torch::Tensor dup_loffs, torch::Tensor dup_counts, torch::Tensor output_sh,
        int64_t S, int64_t num_valid_tokens, int64_t H, int64_t K,
        int64_t R, int64_t rank) {
        TORCH_CHECK(rank == aclshmem_my_pe() && R == aclshmem_n_pes(),
                    "UDMA weighted combine rank/world does not match SHMEM");
        const std::size_t bytes = MoonEPUdmaCombineWorkspaceBytes(S, H, K, R, true);
        EnsureLocalWorkspace(hidden_nvsh, bytes);
        ascend_moonep::ops::MoonEPUdmaCombineWeighted(
            hidden_nvsh, source_topk_weights_sk, sync_buffer, dst,
            dup_groups, dup_loffs, dup_counts, output_sh,
            S, num_valid_tokens, H, K, R, rank, local_workspace_);
    }

private:
    void EnsureLocalWorkspace(const torch::Tensor& hidden_nvsh, std::size_t workspace_bytes) {
        const bool replace_workspace =
            !local_workspace_.defined() ||
            local_workspace_.device() != hidden_nvsh.device() ||
            static_cast<std::size_t>(local_workspace_.numel()) < workspace_bytes;
        if (replace_workspace) {
            if (local_workspace_.defined()) {
                SynchronizeCurrentNpuStream();
            }
            local_workspace_ = torch::empty(
                {static_cast<int64_t>(workspace_bytes)},
                torch::TensorOptions()
                    .device(hidden_nvsh.device())
                    .dtype(torch::kUInt8));
        }
    }


    torch::Tensor local_workspace_;
};

}  // namespace ascend_moonep::torch_classes

static auto shmem_instance_registry =
    torch::jit::class_<ShmemInstance>("AscendMoonEP", "ShmemInstance")
        .def(torch::jit::init<int64_t, int64_t, std::string>())
        .def("init", static_cast<void (ShmemInstance::*)(int64_t)>(&ShmemInstance::Init))
        .def("barrier", &ShmemInstance::Barrier)
        .def("destroy", &ShmemInstance::Destroy)
        .def("is_available", &ShmemInstance::IsAvailable)
        .def("rank", &ShmemInstance::Rank)
        .def("world_size", &ShmemInstance::WorldSize);

static auto prefetch_weight_registry =
    torch::jit::class_<ascend_moonep::torch_classes::PrefetchWeight>("AscendMoonEP", "PrefetchWeight")
        .def(torch::jit::init<int64_t>())
        .def("compute", &ascend_moonep::torch_classes::PrefetchWeight::compute)
        .def("destroy", &ascend_moonep::torch_classes::PrefetchWeight::destroy);


static auto planning_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Planning>("AscendMoonEP", "Planning")
        .def(torch::jit::init<>())
        .def(
            "symmetric_workspace_bytes",
            &ascend_moonep::torch_classes::Planning::symmetric_workspace_bytes)
        .def(
            "local_workspace_elements",
            &ascend_moonep::torch_classes::Planning::local_workspace_elements)
        .def("skips_source_deduplication",
             &ascend_moonep::torch_classes::Planning::skips_source_deduplication)
        .def(
            "compute", &ascend_moonep::torch_classes::Planning::compute, "",
            {torch::arg("topk_idx"), torch::arg("dst"), torch::arg("cu_seqlens"),
             torch::arg("experts_to_copy"), torch::arg("dup_groups"), torch::arg("dup_loffs"),
             torch::arg("dup_counts"), torch::arg("local_workspace"),
             torch::arg("symmetric_workspace_addr"), torch::arg("symmetric_workspace_bytes"),
             torch::arg("num_tokens"), torch::arg("num_valid_tokens"), torch::arg("num_topk"),
             torch::arg("num_experts"), torch::arg("num_max_tokens_per_rank"),
             torch::arg("num_prefetch_slots"), torch::arg("core_num"), torch::arg("rank"),
             torch::arg("world_size"), torch::arg("use_udma"),
             torch::arg("local_counts") = torch::arg::none()});

static auto dispatch_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Dispatch>("AscendMoonEP", "Dispatch")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::Dispatch::compute)
        .def("compute_mxfp8", &ascend_moonep::torch_classes::Dispatch::compute_mxfp8)
        .def("compute_profile", &ascend_moonep::torch_classes::Dispatch::compute_profile);

static auto combine_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Combine>("AscendMoonEP", "Combine")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::Combine::compute)
        .def("compute_weighted", &ascend_moonep::torch_classes::Combine::compute_weighted);

static auto combine_urma_registry =
    torch::jit::class_<ascend_moonep::torch_classes::CombineUrma>("AscendMoonEP", "CombineUrma")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::CombineUrma::compute)
        .def("compute_weighted", &ascend_moonep::torch_classes::CombineUrma::compute_weighted)
        .def("destroy", &ascend_moonep::torch_classes::CombineUrma::destroy);
