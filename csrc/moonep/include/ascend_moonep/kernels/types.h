#pragma once

#include <cstdint>

namespace ascend_moonep {

// Shared host/device launch width. Lives here so unity builds of multiple
// kernels do not redefine a file-local kMoonEPAivNum.
inline constexpr uint32_t kMoonEPAivNum = 32;
inline constexpr uint32_t kMoonEPUdmaCombineQpCount = 2;
inline constexpr uint32_t kMoonEPUdmaCombineBandwidthScratchAlign = 64;
inline constexpr uint32_t kMoonEPUdmaCombineBandwidthStatsStride = 8;
inline constexpr uint32_t kMoonEPUdmaCombineBandwidthStatsElems =
    kMoonEPAivNum * kMoonEPUdmaCombineBandwidthStatsStride;
inline constexpr uint32_t kMoonEPUdmaCombineBandwidthScratchBytes =
    kMoonEPUdmaCombineBandwidthStatsElems * sizeof(int64_t);

struct alignas(8) MoonEPCombineTilingData {
    uint32_t rank;              // current rank
    uint32_t world_size;        // EP size
    uint32_t num_tokens;        // S (capacity: tensor sizes / chunk geometry)
    uint32_t hidden;            // H
    uint32_t num_topk;          // K
    uint32_t block_dim;         // fixed 32 AIV (host always writes 32)
    uint32_t with_weight;       // 1: gather weights → [S,K]; 0: skip
    // NOT spare: the combine kernel reads this as the packed-weights byte
    // offset inside hidden_buf (weight_packed_ path). Host writes 0 today.
    uint32_t reserved;
    // Real (pre-pad) token count for this call; 0 == num_tokens (all rows
    // valid, legacy behavior). Row/token loops stop at num_valid_tokens while
    // every tensor size and the S*K chunk stride stay keyed to num_tokens.
    uint32_t num_valid_tokens;
};

struct alignas(8) MoonEPUdmaCombineTilingData {
    uint32_t S;
    uint32_t H;
    uint32_t K;
    uint32_t R;
    uint32_t rank;
    uint32_t with_weights;
    // Real (pre-pad) token count; 0 == S (legacy: process all S rows).
    uint32_t num_valid_tokens;
};

struct alignas(8) MoonEPDispatchTilingData {
    uint32_t S;
    uint32_t H;
    uint32_t K;
    uint32_t R;
    uint32_t rank;
    uint32_t with_weights;
    // Real (pre-pad) token count for this call; 0 == S (legacy: scatter all
    // S*K rows). Scatter loops stop at num_valid_tokens*K; the S*K symmetric
    // chunk stride (dst encoding) stays keyed to S.
    uint32_t num_valid_tokens;
    // Explicit fan-out for isolated prefetch; 0 preserves legacy selection.
    uint32_t udma_dispatch_qp_count;
};

// Udma dispatch profile ABI (mirrors the UBMEM template-<bool Profile> pattern
// from the timing branch): moonep_dispatch_udma_profile_kernel writes each AIV's
// metrics as an int64 row into a [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]
// GM buffer (profile_cycles_gm); the host reads the buffer back instead of
// kernel printf. Plain (non-profile) kernel passes a dummy pointer that is
// never dereferenced when Profile=false.
inline constexpr uint32_t kMoonEPDispatchUdmaProfileFields = 9;

enum MoonEPDispatchUdmaProfileField : uint32_t {
    kDispatchUdmaProfileTotal = 0,      // full operator wall cycles (incl. barriers)
    kDispatchUdmaProfileTokenScatter,   // token scatter stage cycles
    kDispatchUdmaProfileTokenWqeSubmit, // accumulated WQE fill/submit cycles
    kDispatchUdmaProfileTokenSync,      // token scatter completion sync cycles
    kDispatchUdmaProfileTokenBytes,     // bytes actually handled by this AIV (token)
    kDispatchUdmaProfileWqePackets,     // WQE packets issued by this AIV
    kDispatchUdmaProfileWeightScatter,  // weight scatter stage cycles
    kDispatchUdmaProfileWeightBytes,    // weight bytes scattered by this AIV
    kDispatchUdmaProfileDuplicate,      // duplicate expansion stage cycles
};

// Preserve the existing byte encoding for auto (0) and forced push (1).
// Host extension and device library must both understand forced pull (2).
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
    uint32_t symmetric_dup_rank_counts_offset;
    uint32_t source_dup_tokens_per_tile;
    uint32_t owner_reduce_tile_elems;
    // Real (pre-pad) token count for this call; 0 == num_tokens (legacy:
    // histogram/plan all S*K rows). Row loops (route histogram, dst
    // assignment, source-dup scan) stop at num_valid_tokens*K tokens;
    // workspace layout and every tensor size stay keyed to num_tokens.
    uint32_t num_valid_tokens;
    // MOONEP_PLANNING_SOURCE_DEDUPLICATION_ENABLED=0: 短路整个 source-dup 阶段（dup 扫描 + 3 轮跨卡
    // 握手 + 2 次轮询），只把 dup_counts 清零。dispatch/combine 在 {0,0} 时早退，
    // 且 dst 无负标记时每条 route 都走正常 put，语义自洽 —— 代价是多传重复行。
    // （上游用独立 uint32 槽位；本仓 real-T 已占用 reserved 槽，故借尾部 padding
    // 以 uint8_t 承载，sizeof 仍为 56。）
    uint8_t skip_source_dup;
    // MOONEP_PLANNING_LOAD_STATS_BARRIER_MODE: auto (default) delegates to
    // SHMEM (v3 pull at team_size <= 32, v4 push otherwise). Explicit pull
    // always uses v3; explicit push always uses v4. Only the barrier before
    // gathering per-rank expert counts changes; the counts are still read
    // through the original gather. All EP ranks must use the same mode.
    PlanningLoadStatsBarrierMode load_stats_barrier_mode;
};

// 13 x uint32_t + 2 x uint8_t = 54 B，alignas(8) 补齐到 56 B，尺寸未变。
static_assert(sizeof(PlanningTilingData) == 56,
              "PlanningTilingData ABI must remain 56 bytes");

}  // namespace ascend_moonep
