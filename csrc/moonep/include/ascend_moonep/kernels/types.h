#pragma once

#include <cstdint>

namespace ascend_moonep {

// Shared host/device launch width. Lives here so unity builds of multiple
// kernels do not redefine a file-local kMoonEPAivNum.
inline constexpr uint32_t kMoonEPAivNum = 32;
enum class PlanningLoadStatsBarrierMode : uint8_t {
    kAuto = 0,
    kPush = 1,
    kPull = 2,
};

struct alignas(8) PlanningTilingData {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tokens;
    uint32_t num_topk;
    uint32_t num_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_prefetch_slots;
    uint32_t block_dim;
    uint32_t symmetric_tpe_offset;
    uint32_t owner_reduce_tile_elems;
    // Zero selects all rows. Workspace sizes always use num_tokens.
    uint32_t num_valid_tokens;
    // All EP ranks must use the same barrier before gathering expert counts.
    PlanningLoadStatsBarrierMode load_stats_barrier_mode;
};

static_assert(sizeof(PlanningTilingData) == 48,
              "PlanningTilingData ABI must remain 48 bytes");

}  // namespace ascend_moonep
