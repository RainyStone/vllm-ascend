#pragma once

// MoonEP dispatch UDMA kernel with SIMT weight scatter — migrated from shmem_dev_moonep dispatch_moonep.
// Multi-QP UDMA path: scatter hidden via aclshmemx_udma_qp_put_nbi directly
// into hidden_buf; weights 由 SIMT 线程直接离散写入目标 rank 的 weights_buf。
// DispatchEpilogue 最后直接在 hidden_buf 上展开 duplicate，QP 信号使用独立 sync_buffer。
//
// Token 保留 group 流控，后 16 个非 Token AIV 按算子内常量并行或串行执行 Weight SIMT scatter。

#include "kernel_operator.h"
#include "ascend_moonep/kernels/types.h"
#include "ascend_moonep/kernels/launch.h"
#include "shmem.h"
#include "mxfp8_wire_kernels.h"
#include "device/shmem_def.h"
#include "simt_api/device_sync_functions.h"

namespace DispatchMoonep {

constexpr uint32_t kUdmaWqeBatchSize = 128;
constexpr uint32_t kUdmaWqeBytes = 64;
// 性能路径按运行时数量使用 QP0/1/2/4，传输 QP3/QP5 保持冷置，slot 5 用作 peer credit。
constexpr uint32_t kMaxCreatedUdmaQpCount = 6;
constexpr uint32_t kMaxActiveUdmaQpCount = 4;
constexpr uint32_t kActiveUdmaQpIndices[kMaxActiveUdmaQpCount] = {0, 1, 2, 4};
constexpr uint32_t kPeerCreditFlagSlot = 5;
static_assert(kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1] < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot > kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1]);

// 数据 put 统一 Relax Order：defer 阶段不产生 cqe，submit/immediate 阶段产生 cqe。
// submit/immediate 产生的 CQE 延迟到当前 peer 完成阶段统一回收。
// flag put 单独使用 Strong Order（见 PublishPeerCompletionSignal）。
// aclshmemx_udma_op_config_t 只在 device 编译 pass 可见（shmem.h 用 __CCE_AICORE__ 保护），
// 这几个常量只在 __aicore__ 函数内使用，必须用同样条件包裹，避免 host pass 实例化失败。
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoNoCqeConfig{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaSyncSoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

// Profile 由模板参数 bool 控制（参考 ascend-moonep-timing 分支 UBMEM 版
// kernels/moonep_dispatch.cpp）：MoonEPDispatchUdmaKernelImpl<Profile> 一次性
// 实例化两个 kernel ——
//   moonep_dispatch_udma_kernel          (Profile=false，热路径零计时开销)
//   moonep_dispatch_udma_profile_kernel  (Profile=true，各阶段计时 + 数据量)
// 一次编译两个 launcher 均可用，运行期按需选择，免去手动改开关后重编两次。
// Profile=true 时统计结果写入 GM profile_cycles_gm
// （int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]），由 Host 侧读取
// 并打印；kernel 内不再使用 AscendC::printf，避免 32 AIV x R rank 日志淹没结果。

// UB空间分配
constexpr uint32_t kUdmaWqeScratchBytes = kUdmaWqeBatchSize * kUdmaWqeBytes;
// 一个 SIMT thread block 对应一个 512B weight 冲突窗口。
constexpr uint32_t kWeightGmConflictGroupBytes = 512;
constexpr uint32_t kWeightsPerGmConflictGroup = kWeightGmConflictGroupBytes / sizeof(float);
constexpr uint32_t kWeightSimtThreadCount = kWeightsPerGmConflictGroup;
// Epilogue metadata tile 独立保持 16KiB，不随 Weight slot 大小变化。
constexpr uint32_t kMteUbBytes          = 16 * 1024;
constexpr uint32_t kLocalCopyTileBytes  = 16 * 1024;
constexpr uint32_t slotChunkCount = 8192;
constexpr uint32_t kSlotTensorBytes = slotChunkCount * sizeof(int32_t);
constexpr uint32_t kSlotCompareMaskBytes = ((slotChunkCount / 8 + 31) / 32) * 32;
constexpr uint32_t kSlotSelectUbBytes = 4 * kSlotTensorBytes + kSlotCompareMaskBytes;
constexpr uint32_t kDuplicateHiddenStageBytes = 65504;
constexpr uint32_t kDuplicateHiddenStagingBytes = 2 * kDuplicateHiddenStageBytes;
constexpr uint32_t kDuplicateGroupFields = 3;
constexpr uint32_t kDuplicateGroupStagingBytes = kMteUbBytes;
constexpr uint32_t kDuplicateLoffStagingBytes = kLocalCopyTileBytes;
constexpr uint32_t kDuplicateGroupsPerTile =
    kDuplicateGroupStagingBytes / (kDuplicateGroupFields * sizeof(int32_t));
constexpr uint32_t kAivUbCapacityBytes = 192 * 1024;
constexpr uint32_t kMaxDispatchGroupWidth = 16;
// 128P production topology: two 64P frames, each laid out as 8 direct-link
// rows x 8 columns.  A red-box dispatch group is one 4-row x 4-column tile,
// so each frame contains two row blocks x two left/right sides = four groups.
constexpr uint32_t kDispatchFrameCount = 2;
constexpr uint32_t kDispatchRanksPerFrame = 64;
constexpr uint32_t kDispatchRanksPerDirectRow = 8;
constexpr uint32_t kDispatchRowsPerFrame = 8;
constexpr uint32_t kDispatchGroupRows = 4;
constexpr uint32_t kDispatchGroupColumns = 4;
constexpr uint32_t kDispatchGroupRowBlocks =
    kDispatchRowsPerFrame / kDispatchGroupRows;
constexpr uint32_t kDispatchGroupSides =
    kDispatchRanksPerDirectRow / kDispatchGroupColumns;
constexpr uint32_t kDispatchGroupsPerFrame =
    kDispatchGroupRowBlocks * kDispatchGroupSides;
constexpr uint32_t kTwoFrameDispatchWorldSize =
    kDispatchFrameCount * kDispatchRanksPerFrame;

enum class DispatchGroupSchedule : uint32_t {
    // Keep PR 44's original half-world mapping for every supported world size.
    Legacy = 0,
    // Four rounds to one frame, then four rounds to the other frame.
    Staged = 1,
    // Alternate local/remote frame on every round while retaining a bijective
    // source-group -> destination-group mapping.
    Alternating = 2,
};

// Compile-time schedule selection; changing it requires rebuilding the kernel.
// Staged/Alternating affect exactly 128P. Other supported sizes always retain
// the Legacy mapping. Default to Staged so 128P uses frame-local groups.
constexpr DispatchGroupSchedule kDispatchGroupSchedule =
    DispatchGroupSchedule::Staged;
constexpr int64_t kPeerSyncFlagBytes = 512;
constexpr int64_t kPeerSyncSlotBytes = kMaxCreatedUdmaQpCount * kPeerSyncFlagBytes;
constexpr int64_t kRankSyncSlotBytes = kMaxDispatchGroupWidth * kPeerSyncSlotBytes;
constexpr uint32_t kMaxDispatchAivCount = 32;
constexpr bool kEnableParallelTokenWeight = true;
constexpr int64_t kGroupSyncFlagBytes = 512;
constexpr uint32_t kGroupSyncRoundCount = 4;
constexpr uint32_t kGroupSyncPhasesPerGroup = 2;
constexpr uint32_t kGroupSyncCompletionPhase = 0;
constexpr uint32_t kGroupSyncDonePhase = 1;
constexpr int32_t kStrictGroupSyncMaxWorldSize = 64;
static_assert(kPeerSyncFlagBytes >= sizeof(uint64_t));
static_assert(kPeerSyncFlagBytes % sizeof(uint64_t) == 0);
static_assert(kGroupSyncFlagBytes >= sizeof(uint64_t));
static_assert(kGroupSyncFlagBytes % sizeof(uint64_t) == 0);
static_assert(kMaxDispatchGroupWidth % 2 == 0);
static_assert(kMaxDispatchAivCount > kMaxDispatchGroupWidth);
static_assert((1U << kGroupSyncRoundCount) >= kMaxDispatchGroupWidth);
static_assert(kDispatchGroupRows * kDispatchGroupColumns == kMaxDispatchGroupWidth);
static_assert(
    kDispatchRowsPerFrame * kDispatchRanksPerDirectRow == kDispatchRanksPerFrame);
static_assert(
    kDispatchGroupsPerFrame * kMaxDispatchGroupWidth == kDispatchRanksPerFrame);
static_assert(kDispatchGroupRowBlocks == 2);
static_assert(kDispatchGroupSides == 2);
static_assert(kDispatchGroupsPerFrame == 4);
static_assert(kTwoFrameDispatchWorldSize == 128);
static_assert(kWeightGmConflictGroupBytes % sizeof(float) == 0);
static_assert(kWeightSimtThreadCount == 128);
static_assert(kDuplicateHiddenStagingBytes <= kSlotSelectUbBytes);
// SIMT VF 还需要框架预留 8KiB immediate data UB。
static_assert(kUdmaWqeScratchBytes + kMteUbBytes + kLocalCopyTileBytes + kSlotSelectUbBytes <=
    kAivUbCapacityBytes - 8 * 1024);

// 单次处理route数
constexpr uint32_t kVectorSlotSelectCountAlign = 64;
// hidden 以 BF16 原始字节搬运，统一通过 DataType 推导行宽和理论数据量。
using DataType = uint16_t;
// 模板参数 Profile 的计时辅助（参考 timing 分支 UBMEM 版 DispatchProfileStart/
// DispatchProfileAccumulate）：Profile=false 时整体编译为 no-op，热路径零开销；
// Profile=true 时才调用 GetSystemCycle 并累加周期数。
template <bool Profile>
__forceinline__ __aicore__ uint64_t UdmaProfileStart() {
    if constexpr (Profile) {
        return AscendC::GetSystemCycle();
    }
    return 0;
}

// 内层 detailed 计时开关（wqe_submit / sync 的 GetSystemCycle）。
// 默认 false：外层 bracket（token_scatter / weight_scatter / duplicate / total）
// 不受内层 GetSystemCycle 调用开销污染，各阶段时延与 2 个 bw 精确。用户改为
// true + 重编后，wqe_submit/sync 的逐核分解值才非 0（此时外层 bracket 会再次
// 包含内层计时开销而偏大——不可兼得）。仅影响 GetSystemCycle 调用；字节/包数
// 计数仍由外层 Profile 门控，2 个 bw 所需数据不受影响。
constexpr bool kEnableDetailedProfile = false;

// 内层 detailed 专用 helper：gate on Profile && kEnableDetailedProfile。
// 调用方仅限 DispatchScatterToken 内的 wqe_submit / sync 计时。
template <bool Profile>
__forceinline__ __aicore__ uint64_t UdmaDetailedProfileStart() {
    if constexpr (Profile && kEnableDetailedProfile) {
        return AscendC::GetSystemCycle();
    }
    return 0;
}

template <bool Profile>
__forceinline__ __aicore__ void UdmaDetailedProfileAccumulate(
    uint64_t start,
    uint64_t& cycles) {
    if constexpr (Profile && kEnableDetailedProfile) {
        cycles += AscendC::GetSystemCycle() - start;
    }
}

// 2 QP 性能实验按四个 chunk 为一组，将前三个交给 QP0，最后一个交给 QP1。
__aicore__ inline uint32_t GetChunkQpSlot(int64_t chunk_index, uint32_t active_qp_count)
{
    // 仅在 2 QP 模式启用 3:1 加权分发，其他模式保持原有均匀轮转。
    if (active_qp_count == 2) {
        return chunk_index % 4 == 3 ? 1U : 0U;
    }
    return static_cast<uint32_t>(chunk_index % active_qp_count);
}

// 每个 active AIV 的每个 QP completion flag 独占一个 512B cacheline。
__aicore__ inline __gm__ uint64_t *GetPeerCompletionFlag(
    int32_t src_rank, uint32_t peer_rank_index, uint32_t qp_idx, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        qp_idx * kPeerSyncFlagBytes);
}

// 每个 active AIV 的 peer credit 独占一个 512B cacheline（slot 5）。
__aicore__ inline __gm__ uint64_t *GetPeerCreditFlag(
    int32_t src_rank, uint32_t peer_rank_index, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        kPeerCreditFlagSlot * kPeerSyncFlagBytes);
}

// credit 同时编码 kernel 轮次和 group 代次，异步 peer 不会误消费旧值。
__aicore__ inline uint64_t GetPeerCreditToken(uint64_t magic, uint32_t group, uint32_t group_count)
{
    return magic * (static_cast<uint64_t>(group_count) + 1U) + group + 1U;
}

// 每个 active AIV 的每轮 barrier flag 独占一个 512B 区域。
__aicore__ inline __gm__ uint64_t *GetGroupSyncFlag(
    uint32_t aiv_index, uint32_t round, __gm__ uint8_t *group_sync_buffer)
{
    const int64_t flag_index = static_cast<int64_t>(aiv_index) * kGroupSyncRoundCount + round;
    return reinterpret_cast<__gm__ uint64_t *>(group_sync_buffer + flag_index * kGroupSyncFlagBytes);
}

// Group sync token 按初始化、各 group completion、各 group done 的顺序单调递增。
__aicore__ inline uint64_t GetGroupSyncInitToken(uint64_t magic, uint32_t group_count)
{
    const uint64_t token_count = static_cast<uint64_t>(group_count) * kGroupSyncPhasesPerGroup + 1U;
    return magic * token_count + 1U;
}

__aicore__ inline uint64_t GetGroupSyncPhaseToken(
    uint64_t magic, uint32_t group, uint32_t group_count, uint32_t phase)
{
    const uint64_t token_count = static_cast<uint64_t>(group_count) * kGroupSyncPhasesPerGroup + 1U;
    const uint64_t group_token_offset =
        static_cast<uint64_t>(group) * kGroupSyncPhasesPerGroup + phase + 2U;
    return magic * token_count + group_token_offset;
}

// Active AIV 使用四轮 dissemination barrier，每个 flag 始终保持单写者、单读者。
__aicore__ inline void SyncActiveAivs(uint32_t aiv_index, uint32_t active_aiv_count,
    uint64_t sync_token, __gm__ uint8_t *group_sync_buffer)
{
    uint32_t distance = 1U;
    uint32_t round = 0U;
    // 每轮传播范围翻倍，16 个 active AIV 最多经过四轮完成严格同步。
    while (distance < active_aiv_count) {
        const uint32_t next_aiv = (aiv_index + distance) % active_aiv_count;
        __gm__ uint64_t *next_flag = GetGroupSyncFlag(next_aiv, round, group_sync_buffer);
        *next_flag = sync_token;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(next_flag));

        // 当前 AIV 只轮询自己的独占 flag，GE 允许安全消费已经推进到下一代的 token。
        aclshmem_uint64_wait_until(
            GetGroupSyncFlag(aiv_index, round, group_sync_buffer), ACLSHMEM_CMP_GE, sync_token);
        distance <<= 1U;
        ++round;
    }
}

// 小于 16P 时全部 rank 构成一个 group，其余规模继续按 16 卡拆分 group。
__aicore__ inline uint32_t GetDispatchGroupWidth(int32_t world_size)
{
    return world_size < static_cast<int32_t>(kMaxDispatchGroupWidth) ?
        static_cast<uint32_t>(world_size) : kMaxDispatchGroupWidth;
}

// group 流控要求偶数 rank，并保证全部 rank 能完整拆分到等宽 group；kernel 固定启动 32 AIV，
// 前 group_width 个执行 Hidden，其余 AIV 与 Hidden 并行执行 Weight。
__aicore__ inline bool CanUseGroupFlowControl(int32_t world_size, int64_t aiv_count)
{
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    return world_size >= 2 && world_size % 2 == 0 &&
        static_cast<uint32_t>(world_size) % group_width == 0 &&
        aiv_count == static_cast<int64_t>(kMaxDispatchAivCount) &&
        static_cast<int64_t>(group_width) < aiv_count;
}

__aicore__ inline bool UseTwoFrameDispatchSchedule(int32_t world_size)
{
    return kDispatchGroupSchedule != DispatchGroupSchedule::Legacy &&
        world_size == static_cast<int32_t>(kTwoFrameDispatchWorldSize);
}

// 将 128P 的八轮拆成“是否翻转目标框”和“框内子轮次”。两种策略只改变二者的交错顺序：
//   Alternating: frame_toggle = 0,1,0,1,...; subround = 0,0,1,1,2,2,3,3.
//   Staged     : frame_toggle = 0,0,0,0,1,1,1,1; subround = 0,1,2,3,0,1,2,3.
// 参数 group 表示当前逻辑发送轮次（0..7），不是源/目标红框 group 的编号。
// frame_toggle 还要和下方的 source_group_side 组合，单独的 0/1 不直接等价于本框/跨框。
// 这里不引入全局 barrier，仍沿用 PR 44 的 completion/credit 链，各 active AIV 异步推进。
__aicore__ inline uint32_t GetDispatchFrameToggle(uint32_t group)
{
    if constexpr (kDispatchGroupSchedule == DispatchGroupSchedule::Alternating) {
        // 轮次奇偶位作为 frame_toggle，使目标框逐轮交替。
        return group % kDispatchFrameCount;
    }
    // 每四轮切换一次 frame_toggle，使同一目标框连续处理四个框内子轮次。
    return group / kDispatchGroupsPerFrame;
}

__aicore__ inline uint32_t GetDispatchFrameSubround(uint32_t group)
{
    if constexpr (kDispatchGroupSchedule == DispatchGroupSchedule::Alternating) {
        // 每相邻两轮共用一个 subround，仅切换 frame_toggle。
        return group / kDispatchFrameCount;
    }
    // 每四轮依次枚举 subround 0..3，然后在另一个 frame_toggle 下重复。
    return group % kDispatchGroupsPerFrame;
}

__aicore__ inline int32_t BuildTwoFrameDispatchRank(
    uint32_t frame, uint32_t group_row, uint32_t group_side, uint32_t group_rank_index)
{
    const uint32_t lane_row = group_rank_index / kDispatchGroupColumns;
    const uint32_t lane_column = group_rank_index % kDispatchGroupColumns;
    const uint32_t row = group_row * kDispatchGroupRows + lane_row;
    const uint32_t column = group_side * kDispatchGroupColumns + lane_column;
    return static_cast<int32_t>(
        frame * kDispatchRanksPerFrame + row * kDispatchRanksPerDirectRow + column);
}

// 返回 rank 在当前 16P group 内的序号。128P 使用框内 4x4 红框布局；
// 其他规模保留 PR 44 原有的跨 half-world group 映射。
__aicore__ inline uint32_t GetGroupRankIndex(int32_t rank, int32_t world_size)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t column = local_rank % kDispatchRanksPerDirectRow;
        // 将 rank 在 4x4 红框内的 (行偏移, 列偏移) 按行展开为 0..15；该编号用于定位
        // peer 同步槽，且与 BuildTwoFrameDispatchRank 使用的组内编号完全一致。
        return (row % kDispatchGroupRows) * kDispatchGroupColumns +
            column % kDispatchGroupColumns;
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t half_group_width = GetDispatchGroupWidth(world_size) / 2;
    return static_cast<uint32_t>(rank / half_world_size) * half_group_width +
        static_cast<uint32_t>(rank % static_cast<int32_t>(half_group_width));
}

// 根据相对 group 和 group 内序号，返回当前核真正操作的全局 dst rank。
// 128P alternating policy:
//   left source group  : local, remote, local, remote, ...
//   right source group : remote, local, remote, local, ...
// For every round the transform is bijective, so every destination red-box
// group receives from exactly one source red-box group.
__aicore__ inline int32_t GetGroupDstRank(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t source_frame = static_cast<uint32_t>(rank) / kDispatchRanksPerFrame;
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t source_row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t source_column = local_rank % kDispatchRanksPerDirectRow;
        const uint32_t source_group_row = source_row / kDispatchGroupRows;
        const uint32_t source_group_side = source_column / kDispatchGroupColumns;

        // frame_toggle：0/1 的框选择相位，需要结合 source_group_side 才能判断本框/跨框。
        // subround   ：0..3 的框内目标序号，枚举目标框中的四个红框 group。
        const uint32_t frame_toggle = GetDispatchFrameToggle(group);
        const uint32_t subround = GetDispatchFrameSubround(group);

        // 将 subround 看成两位二进制数：高位是 row_delta，低位是 side_delta。
        //
        //   subround（二进制）  row_delta  side_delta  相对目标 group
        //          0（00）          0           0       同行块、同侧
        //          1（01）          0           1       同行块、换侧
        //          2（10）          1           0       换行块、同侧
        //          3（11）          1           1       换行块、换侧
        const uint32_t group_row_delta = subround / 2U;
        const uint32_t group_side_delta = subround % 2U;

        // source_frame、source_group_side 和 frame_toggle 都只取 0/1。这里的异或不是
        // 哈希，而是“每遇到一个 1 就翻转一次目标框”；两个 1 会相互抵消：
        //
        //   源 group 位置   toggle=0   toggle=1
        //   左侧 (0)        本框       对框
        //   右侧 (1)        对框       本框
        //
        // 因而每一轮左右两侧 group 的本框/跨框方向互补，错开使用两级链路。
        const uint32_t destination_frame =
            source_frame ^ source_group_side ^ frame_toggle;
        // row_delta=0 保持上下 row block；row_delta=1 在两个 row block 间切换。
        const uint32_t destination_group_row =
            (source_group_row + group_row_delta) % kDispatchGroupRowBlocks;
        // side_delta=0 保持左右侧；side_delta=1 在左、右 group 间切换。
        const uint32_t destination_group_side = source_group_side ^ group_side_delta;

        return BuildTwoFrameDispatchRank(
            destination_frame, destination_group_row, destination_group_side, group_rank_index);
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2;
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;
    const uint32_t rank_group = static_cast<uint32_t>(rank % half_world_size) /
        half_group_width;
    const uint32_t peer_group = (rank_group + group) % group_count;
    return static_cast<int32_t>(group_rank_index / half_group_width) * half_world_size +
        static_cast<int32_t>(peer_group * half_group_width + group_rank_index % half_group_width);
}

// 返回当前 group 中会向本 rank 发送数据的真实源 rank。
// 128P 路径严格使用 GetGroupDstRank 的逆变换，保持 completion/credit 槽一一对应。
__aicore__ inline int32_t GetGroupIncomingPeer(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t destination_frame = static_cast<uint32_t>(rank) / kDispatchRanksPerFrame;
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t destination_row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t destination_column = local_rank % kDispatchRanksPerDirectRow;
        const uint32_t destination_group_row = destination_row / kDispatchGroupRows;
        const uint32_t destination_group_side = destination_column / kDispatchGroupColumns;

        // 使用与正向映射完全相同的轮次解码结果，逐项撤销 side、row、frame 变换。
        const uint32_t frame_toggle = GetDispatchFrameToggle(group);
        const uint32_t subround = GetDispatchFrameSubround(group);
        const uint32_t group_row_delta = subround / 2U;
        const uint32_t group_side_delta = subround % 2U;
        // 异或是自身的逆运算：对同一位异或两次会还原，即 x ^ b ^ b == x。
        // 因此先恢复源 group 的左右侧，再使用同一公式反推出源框。
        const uint32_t source_group_side = destination_group_side ^ group_side_delta;
        // 撤销 GetGroupDstRank 中对两个 row block 所做的循环偏移。
        const uint32_t source_group_row =
            (destination_group_row + kDispatchGroupRowBlocks - group_row_delta) %
            kDispatchGroupRowBlocks;
        const uint32_t source_frame =
            destination_frame ^ source_group_side ^ frame_toggle;

        return BuildTwoFrameDispatchRank(
            source_frame, source_group_row, source_group_side, group_rank_index);
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2;
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;

    const uint32_t rank_group = static_cast<uint32_t>(rank % half_world_size) / half_group_width;
    const uint32_t incoming_group = (rank_group + group_count - group % group_count) % group_count;

    return static_cast<int32_t>(group_rank_index / half_group_width) * half_world_size +
        static_cast<int32_t>(incoming_group * half_group_width + group_rank_index % half_group_width);
}

// 当前 group 完成后，credit 发给下一相对 group 中会向本 rank 发送数据的源 rank。
__aicore__ inline int32_t GetNextGroupCreditPeer(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    return GetGroupIncomingPeer(rank, world_size, group + 1U, group_rank_index);
}

__aicore__ inline void CopyLocalBytes(GM_ADDR destination_gm, GM_ADDR source_gm, int64_t bytes,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &copy_buffer)
{
    AscendC::LocalTensor<uint8_t> local_tensor = copy_buffer.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> source_tensor;
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);

    for (int64_t copied_bytes = 0; copied_bytes < bytes; copied_bytes += kLocalCopyTileBytes) {
        int64_t current_tile_bytes = bytes - copied_bytes;
        if (current_tile_bytes > static_cast<int64_t>(kLocalCopyTileBytes)) {
            current_tile_bytes = kLocalCopyTileBytes;
        }
        AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
        AscendC::DataCopyExtParams copy_parameters {
            1, static_cast<uint32_t>(current_tile_bytes), 0, 0, 0};
        AscendC::DataCopyPad(local_tensor, source_tensor[copied_bytes], copy_parameters, pad_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(destination_tensor[copied_bytes], local_tensor, copy_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void DispatchSplitRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    if (total <= 0 || part_count <= 0 || part_index < 0 || part_index >= part_count) {
        range_begin = 0;
        range_end = 0;
        return;
    }
    const int64_t base_count = total / part_count;
    const int64_t remainder = total - base_count * part_count;
    range_begin = part_index * base_count + (part_index < remainder ? part_index : remainder);
    range_end = range_begin + base_count + (part_index < remainder ? 1 : 0);
}

// Weight 按 512B GM 冲突窗口分核，避免相邻 AIV 拆分同一个 128-float route group。
__aicore__ inline void DispatchSplitWeightRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    const int64_t group_size = static_cast<int64_t>(kWeightsPerGmConflictGroup);
    const int64_t group_count = total > 0 ? total / group_size + (total % group_size != 0 ? 1 : 0) : 0;
    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(group_count, part_count, part_index, group_begin, group_end);
    range_begin = group_begin * group_size;
    range_end = group_end * group_size;
    if (range_begin > total) {
        range_begin = total;
    }
    if (range_end > total) {
        range_end = total;
    }
}

__aicore__ inline void CopyGmInt32ToUb(AscendC::LocalTensor<int32_t> destination_ub,
    __gm__ int32_t *source_gm, uint32_t element_count)
{
    AscendC::GlobalTensor<int32_t> source_tensor;
    source_tensor.SetGlobalBuffer(source_gm, element_count);
    AscendC::DataCopyParams copy_parameters {
        1, static_cast<uint16_t>(element_count * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(
        destination_ub, source_tensor, copy_parameters, AscendC::DataCopyPadParams {});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
}

__aicore__ inline void CopyGmBytesToUb(AscendC::LocalTensor<uint8_t> destination_ub,
    GM_ADDR source_gm, uint32_t bytes, AscendC::TEventID event_id)
{
    AscendC::GlobalTensor<uint8_t> source_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_ub, source_tensor, copy_parameters, pad_parameters);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
}

__aicore__ inline void IssueUbBytesToGm(GM_ADDR destination_gm,
    AscendC::LocalTensor<uint8_t> source_ub, uint32_t bytes)
{
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_tensor, source_ub, copy_parameters);
}

// 每个 Token AIV 初始化自己的 completion/credit cacheline，随后完成一次局部严格同步。
__aicore__ inline void PrepareTokenScatterPeerSignals(int32_t current_rank,
    uint32_t group_rank_index, uint64_t magic, uint32_t active_qp_count,
    uint32_t active_aiv_count, uint32_t group_count,
    __gm__ uint8_t *sync_buffer, __gm__ uint8_t *group_sync_buffer)
{
    // 每个 active QP 使用独立 completion cacheline。
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        __gm__ uint64_t *signal_flag = GetPeerCompletionFlag(current_rank, group_rank_index, qp_idx, sync_buffer);
        *signal_flag = magic;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(signal_flag));
    }
    __gm__ uint64_t *credit_flag = GetPeerCreditFlag(current_rank, group_rank_index, sync_buffer);
    *credit_flag = 0;
    dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(credit_flag));

    SyncActiveAivs(group_rank_index, active_aiv_count,
        GetGroupSyncInitToken(magic, group_count), group_sync_buffer);
}

// 每个 active AIV 只轮询自己当前目标 peer 为本源 rank 发布的 credit。
__aicore__ inline void WaitPeerCredit(uint32_t group, int32_t dst_rank,
    int32_t current_rank, uint32_t current_rank_index, uint64_t magic,
    uint32_t group_count, __gm__ uint8_t *sync_buffer)
{
    // self 不占用远端 UDMA 接收资源，因此无需等待远端 credit。
    if (dst_rank == current_rank) {
        return;
    }
    const uint64_t credit_token = GetPeerCreditToken(magic, group, group_count);
    aclshmem_uint64_wait_until(
        GetPeerCreditFlag(dst_rank, current_rank_index, sync_buffer), ACLSHMEM_CMP_EQ, credit_token);
}

// 接收方只轮询当前入向 peer 对应的独占 completion cacheline。
__aicore__ inline void WaitPeerCompletionSignal(int32_t incoming_peer,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count,
    __gm__ uint8_t *sync_buffer)
{
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        aclshmem_uint64_wait_until(
            GetPeerCompletionFlag(incoming_peer, current_rank_index, qp_idx, sync_buffer),
            ACLSHMEM_CMP_EQ, magic);
    }
}

// 当前 AIV 使用自己的 completion cacheline，向当前 dst 的全部 active QP 追加 SO。
__aicore__ inline void PublishPeerCompletionSignal(int32_t dst_rank,
    int32_t current_rank, uint32_t group_rank_index, uint32_t active_qp_count,
    __gm__ uint8_t *sync_buffer, __ubuf__ uint8_t *udma_wqe_buffer)
{
    // 每个 active QP 都追加一个 SO，确保该 QP 上的 RO 对目标 peer 可见。
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        __gm__ uint64_t *signal_flag = GetPeerCompletionFlag(
            current_rank, group_rank_index, qp_idx, sync_buffer);

        // UDMA 不支持 self put，本地数据已由当前 AIV 完成。
        if (dst_rank == current_rank) {
            continue;
        }
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kUdmaSyncSoCqeConfig>(
            signal_flag, signal_flag, reinterpret_cast<__ubuf__ uint64_t *>(udma_wqe_buffer),
            1, dst_rank, qp_idx, EVENT_ID0);
    }
}

// 当前 AIV 收到 completion 后，用自己的 credit cacheline 授权下一入向 peer。
__aicore__ inline void PublishNextPeerCredit(uint32_t group,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint64_t magic, uint32_t group_count, __gm__ uint8_t *sync_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const int32_t next_peer = GetNextGroupCreditPeer(
        current_rank, world_size, group, group_rank_index);
    // self 的本地复制不占用远端接收资源，不需要跨 rank 发布 credit。
    if (next_peer == current_rank) {
        return;
    }

    constexpr uint32_t credit_word_count = kPeerSyncFlagBytes / sizeof(uint64_t);
    const uint64_t next_credit_token = GetPeerCreditToken(magic, group + 1U, group_count);
    // 复用 local copy UB 生成 credit cacheline，避免为单一用途额外分配 buffer。
    AscendC::LocalTensor<uint64_t> credit_local = local_copy_buffer.Get<uint64_t>();
    // 发送完整 512B cacheline，避免远端轮询与相邻 peer 同步位发生读写冲突。
    for (uint32_t i = 0; i < credit_word_count; ++i) {
        credit_local.SetValue(i, i == 0U ? next_credit_token : 0U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    __gm__ uint64_t *local_credit = GetPeerCreditFlag(current_rank, group_rank_index, sync_buffer);
    __gm__ uint64_t *remote_credit = reinterpret_cast<__gm__ uint64_t *>(
        aclshmem_ptr(local_credit, next_peer));
    AscendC::GlobalTensor<uint64_t> remote_credit_tensor;
    remote_credit_tensor.SetGlobalBuffer(remote_credit, credit_word_count);
    AscendC::DataCopy(remote_credit_tensor, credit_local, credit_word_count);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

// 每个 active AIV 完成当前 peer，64P 及以下在 completion 和 group 结束位置统一锁步。
__aicore__ inline void CompleteTokenScatterPeerWithSignal(uint32_t group, int32_t dst_rank,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count, bool enable_strict_group_sync,
    __gm__ uint8_t *sync_buffer, __gm__ uint8_t *group_sync_buffer,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const uint32_t active_aiv_count = GetDispatchGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / active_aiv_count;
    PublishPeerCompletionSignal(
        dst_rank, current_rank, group_rank_index, active_qp_count, sync_buffer, udma_wqe_buffer);

    // 当前 AIV 的序号决定入向源 peer，当前 rank 的组内序号决定远端 sender 使用的 completion 槽。
    const int32_t incoming_peer = GetGroupIncomingPeer(current_rank, world_size, group, group_rank_index);
    WaitPeerCompletionSignal(
        incoming_peer, current_rank_index, magic, active_qp_count, sync_buffer);

    // 64P 及以下先等齐本 rank 的全部 Token AIV，再允许任一 AIV 发布下一轮 credit。
    if (enable_strict_group_sync) {
        SyncActiveAivs(group_rank_index, active_aiv_count,
            GetGroupSyncPhaseToken(magic, group, group_count, kGroupSyncCompletionPhase),
            group_sync_buffer);
    }

    // 最后一个 group 不再启动下一轮，因此只需要完成当前入向 SO 确认。
    if (group + 1U < group_count) {
        PublishNextPeerCredit(
            group, current_rank, world_size, group_rank_index, magic, group_count,
            sync_buffer, local_copy_buffer);
    }

    // self 路径没有 UDMA WQE，不访问 self QP 上下文。
    if (dst_rank != current_rank) {
        // 入向 completion 已完成，且需要时已放行下一 peer；此时一次性回收当前出向 peer 的全部 CQE。
        for (uint32_t qp_i = 0; qp_i < active_qp_count; ++qp_i) {
            aclshmemx_udma_qp_quiet(dst_rank, kActiveUdmaQpIndices[qp_i]);
        }
    }

    // 64P 及以下在 group 尾部等齐 credit 发布和 CQE 回收，更大规模保持各 AIV 异步推进。
    if (enable_strict_group_sync) {
        SyncActiveAivs(group_rank_index, active_aiv_count,
            GetGroupSyncPhaseToken(magic, group, group_count, kGroupSyncDonePhase),
            group_sync_buffer);
    }
}

// 只有编码槽数满足右移解码约束时，才启用分块 rank 向量筛选。
__aicore__ inline bool CanUseVectorSlotSelect(int64_t route_count)
{
    if (route_count <= 0 || (route_count & (route_count - 1)) != 0) {
        return false;
    }
    uint32_t slot_shift = 0;
    for (int64_t value = route_count; value > 1; value >>= 1) {
        ++slot_shift;
    }
    return slot_shift <= 31;
}

// 第一阶段函数：向量筛选 primary dst，并聚合下发 token WQE。
// template <bool Profile>：与 UBMEM 版一致，用模板参数取代 constexpr 开关；
// Profile=false 时 GetSystemCycle 计时全部编译为 no-op，计数通过引用参数带回。
template <bool Profile>
__aicore__ inline uint64_t DispatchScatterToken(
    GM_ADDR hidden_gm,
    GM_ADDR dst_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR sync_buffer_gm,
    int64_t num_tokens, int64_t hidden_dim, int64_t num_topk,
    int64_t nvs_slots, uint64_t magic,
    uint32_t active_qp_count,
    uint64_t &wqe_submit_cycles,
    uint64_t &wqe_submit_packets,
    uint64_t &sync_cycles,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    __gm__ uint8_t *hidden = reinterpret_cast<__gm__ uint8_t *>(hidden_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    // route_count is the *walk bound* (real routed rows); nvs_slots is the
    // dst decode stride (capacity S*K chunk geometry). They differ once the
    // host passes num_valid_tokens < S.
    const int64_t route_count = num_tokens * num_topk;
    const int64_t hidden_row_bytes = hidden_dim * sizeof(DataType);
    __gm__ uint8_t *hidden_window = reinterpret_cast<__gm__ uint8_t *>(hidden_buf_gm);
    __gm__ uint8_t *sync_buffer = reinterpret_cast<__gm__ uint8_t *>(sync_buffer_gm);
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int32_t current_rank = aclshmem_my_pe();
    const int32_t world_size = aclshmem_n_pes();
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;
    // Token 控制区后的起始 32KiB 专门保存本 rank 的局部同步 flag。
    __gm__ uint8_t *group_sync_buffer =
        sync_buffer + static_cast<uint64_t>(world_size) * kRankSyncSlotBytes;
    const uint32_t group_rank_index = static_cast<uint32_t>(aiv_index) % group_width;
    const uint32_t current_rank_index = GetGroupRankIndex(current_rank, world_size);
    // 卡数在 kernel 运行期间不变，只计算一次严格 group 同步开关。
    const bool enable_strict_group_sync = world_size <= kStrictGroupSyncMaxWorldSize;
    uint64_t transferred_bytes = 0;

    // 步骤 0：Token AIV 初始化独占信号，并在局部严格同步后开始下发。
    PrepareTokenScatterPeerSignals(
        current_rank, group_rank_index, magic, active_qp_count,
        group_width, group_count, sync_buffer, group_sync_buffer);

    if (CanUseVectorSlotSelect(nvs_slots)) {
        // 步骤 1：将 dst 分块搬入 UB，并为筛选结果保留独立索引区，避免覆盖原始 dst。
        const uint32_t tensor_bytes = slotChunkCount * sizeof(int32_t);
        const uint32_t compare_mask_bytes = ((slotChunkCount / 8 + 31) / 32) * 32;
        AscendC::LocalTensor<int32_t> dst_local =
            slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, 0);
        AscendC::LocalTensor<int32_t> dst_rank_tensor =
            slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes);
        AscendC::LocalTensor<int32_t> route_indices =
            slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes * 2);
        AscendC::LocalTensor<int32_t> selected_route_indices =
            slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes * 3);
        AscendC::LocalTensor<uint8_t> compare_mask =
            slot_select_buffer.GetWithOffset<uint8_t>(compare_mask_bytes, tensor_bytes * 4);

        AscendC::GlobalTensor<int32_t> dst_global;
        dst_global.SetGlobalBuffer(encoded_destinations, route_count);
        uint32_t slot_shift = 0;
        for (int64_t value = nvs_slots; value > 1; value >>= 1) {
            ++slot_shift;
        }

        // 步骤 2：每个 active AIV 独立遍历 peer 序列，group 0 直接发送，后续 peer 等待独占 credit。
        for (uint32_t group = 0; group < group_count; ++group) {
            const int32_t dst_rank = GetGroupDstRank(current_rank, world_size, group, group_rank_index);

            // 后续 peer 只消费 "目标端为当前源 rank" 发布的本代 credit。
            if (group > 0U) {
                WaitPeerCredit(
                    group, dst_rank, current_rank, current_rank_index, magic, group_count, sync_buffer);
            }

            // 当前 AIV 完整处理当前 peer 的所有 chunk，再进入自己的下一个 peer。
            for (int64_t chunk_start = 0; chunk_start < route_count; chunk_start += slotChunkCount) {
                const int64_t chunk_index = chunk_start / static_cast<int64_t>(slotChunkCount);
                const uint32_t qp_slot = GetChunkQpSlot(chunk_index, active_qp_count);
                const uint32_t qp_idx = kActiveUdmaQpIndices[qp_slot];

                const int64_t remaining_count = route_count - chunk_start;
                const uint32_t chunk_count = static_cast<uint32_t>(
                    remaining_count > static_cast<int64_t>(slotChunkCount) ? slotChunkCount : remaining_count);
                const uint32_t padded_count =
                    ((chunk_count + kVectorSlotSelectCountAlign - 1) /
                    kVectorSlotSelectCountAlign) * kVectorSlotSelectCountAlign;

                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::DataCopyExtParams dst_copy_parameters {
                    1, static_cast<uint32_t>(chunk_count * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> dst_pad_parameters {false, 0, 0, 0};
                AscendC::DataCopyPad(
                    dst_local, dst_global[chunk_start], dst_copy_parameters, dst_pad_parameters);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                // negative dst 右移后不匹配非负 rank，因此 token 列表只包含 primary route。
                AscendC::ShiftRight(
                    dst_rank_tensor, dst_local, static_cast<int32_t>(slot_shift), padded_count);
                AscendC::CreateVecIndex(
                    route_indices, static_cast<int32_t>(chunk_start), padded_count);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

                AscendC::Compares(compare_mask, dst_rank_tensor, dst_rank, AscendC::CMPMODE::EQ, padded_count);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t selected_route_count = 0;
                AscendC::GatherMask(selected_route_indices, route_indices,
                    compare_mask.ReinterpretCast<uint32_t>(), true, chunk_count,
                    {1U, 1U, 0U, 0U}, selected_route_count);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                // 每个 peer 固定由唯一 sender 处理完整筛选列表，保留全局 QP 流量配比和完整 WQE batch。
                const uint64_t local_selected_count = selected_route_count;
                // 本核数据量按实际负责的 primary route 累加，同时包含本地复制和远端发送。
                transferred_bytes += local_selected_count * static_cast<uint64_t>(hidden_row_bytes);

                // 步骤 4：整个 chunk 使用同一个 QP，筛选列表内只负责生成并批量提交 WQE。
                const bool profile_wqe_submit = dst_rank != current_rank && local_selected_count > 0;
                uint64_t wqe_submit_start_cycle = UdmaDetailedProfileStart<Profile>();
                if constexpr (Profile && kEnableDetailedProfile) {
                    // 只统计远端 WQE 生成和提交，本地拷贝不属于发包路径。
                    if (profile_wqe_submit) {
                        wqe_submit_start_cycle = AscendC::GetSystemCycle();
                    }
                }

                // dst_rank 在整个筛选列表内不变，整体分流避免每条 route 重复判断。
                if (dst_rank == current_rank) {
                    // 本端拷贝，ubmem逻辑 -> 感觉可以并到duplicate阶段 -> 此处不做是因为单核ubmem会拖慢带宽
                    for (uint64_t selected = 0; selected < local_selected_count; ++selected) {
                        const int64_t route_index = selected_route_indices.GetValue(selected);
                        const int64_t token_index = route_index / num_topk;
                        // 输出位置始终按当前 route 的真实 dst 解码。
                        const int64_t output_offset =
                            dst_local.GetValue(route_index - chunk_start) % nvs_slots;
                        __gm__ uint8_t *hidden_destination =
                            hidden_window + output_offset * hidden_row_bytes;
                        // hidden 的内存类型由 Host 分配方式决定，kernel 始终读取真实 token 行。
                        __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                        CopyLocalBytes(reinterpret_cast<GM_ADDR>(hidden_destination),
                            reinterpret_cast<GM_ADDR>(hidden_source), hidden_row_bytes, local_copy_buffer);
                    }
                } else {
                    aclshmemx_submit_state_t udma_submit_state{};
                    aclshmemx_defer_t defer_action(udma_submit_state);
                    aclshmemx_submit_t submit_action(udma_submit_state);

                    // 每批前 N-1 条只填 WQE，最后一条固定提交，消除逐 WQE 的 submit 判断。
                    for (uint64_t batch_start = 0; batch_start < local_selected_count; batch_start += kUdmaWqeBatchSize) {
                        const uint64_t batch_end = local_selected_count - batch_start > kUdmaWqeBatchSize ?
                            batch_start + kUdmaWqeBatchSize : local_selected_count;

                        // 当前 batch 除最后一条外全部 defer。
                        for (uint64_t selected = batch_start; selected + 1 < batch_end; ++selected) {
                            const int64_t route_index = selected_route_indices.GetValue(selected);
                            const int64_t token_index = route_index / num_topk;
                            const int64_t output_offset =
                                dst_local.GetValue(route_index - chunk_start) % nvs_slots;
                            __gm__ uint8_t *hidden_destination =
                                hidden_window + output_offset * hidden_row_bytes;
                            // hidden 的内存类型由 Host 分配方式决定，kernel 始终读取真实 token 行。
                            __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoNoCqeConfig>(hidden_destination, hidden_source,
                                udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                                EVENT_ID0, defer_action);
                        }

                        // 当前 batch 最后一条填完 WQE 后立即提交整批。
                        const uint64_t selected = batch_end - 1;
                        const int64_t route_index = selected_route_indices.GetValue(selected);
                        const int64_t token_index = route_index / num_topk;
                        const int64_t output_offset =
                            dst_local.GetValue(route_index - chunk_start) % nvs_slots;
                        __gm__ uint8_t *hidden_destination =
                            hidden_window + output_offset * hidden_row_bytes;
                        // hidden 的内存类型由 Host 分配方式决定，kernel 始终读取真实 token 行。
                        __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoCqeConfig>(hidden_destination, hidden_source,
                            udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                            EVENT_ID0, submit_action);
                    }
                }
                if constexpr (Profile) {
                    // selected_route_count 同时就是本轮远端 WQE 数。
                    if (profile_wqe_submit) {
                        wqe_submit_packets += local_selected_count;
                    }
                }
                if constexpr (Profile && kEnableDetailedProfile) {
                    if (profile_wqe_submit) {
                        wqe_submit_cycles += AscendC::GetSystemCycle() - wqe_submit_start_cycle;
                    }
                }
            }

            // 步骤 5：向同一 dst/QP 追加 completion SO，等齐入向 completion、转发下一轮 credit 后统一回收 CQE。
            uint64_t sync_start_cycle = UdmaDetailedProfileStart<Profile>();
            CompleteTokenScatterPeerWithSignal(group, dst_rank,
                current_rank, world_size, group_rank_index, current_rank_index,
                magic, active_qp_count, enable_strict_group_sync, sync_buffer, group_sync_buffer,
                udma_wqe_buffer, local_copy_buffer);
            UdmaDetailedProfileAccumulate<Profile>(sync_start_cycle, sync_cycles);
        }
        return transferred_bytes;
    }

    // 非 2 次幂 route_count 无法用右移提取 rank，标量 fallback 沿用相同 peer 流控。
    // 标量路径同样由每个 active AIV 独立遍历目标 peer。
    for (uint32_t group = 0; group < group_count; ++group) {
        const int32_t dst_rank = GetGroupDstRank(current_rank, world_size, group, group_rank_index);
        // 后续 peer 必须先消费目标端在完成上一轮入向数据后转发的独占 credit。
        if (group > 0U) {
            WaitPeerCredit(
                group, dst_rank, current_rank, current_rank_index, magic, group_count, sync_buffer);
        }

        for (int64_t route_index = 0; route_index < route_count; ++route_index) {
            const int64_t encoded_destination = encoded_destinations[route_index];
            if (encoded_destination < 0) {
                continue;
            }
            const int64_t flat_destination = encoded_destination;
            const int32_t route_dst_rank = static_cast<int32_t>(flat_destination / nvs_slots);
            if (route_dst_rank != dst_rank) {
                continue;
            }

            const int64_t destination_local_offset = flat_destination % nvs_slots;
            const int64_t token_index = route_index / num_topk;
            const uint32_t qp_slot = GetChunkQpSlot(route_index, active_qp_count);
            const uint32_t qp_idx = kActiveUdmaQpIndices[qp_slot];
            // 标量路径命中本核负责的目标 rank 后，累加本核实际处理的数据量。
            transferred_bytes += static_cast<uint64_t>(hidden_row_bytes);

            __gm__ uint8_t *hidden_destination =
                hidden_window + destination_local_offset * hidden_row_bytes;
            __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
            if (route_dst_rank == current_rank) {
                CopyLocalBytes(reinterpret_cast<GM_ADDR>(hidden_destination),
                    reinterpret_cast<GM_ADDR>(hidden_source), hidden_row_bytes, local_copy_buffer);
            } else {
                uint64_t wqe_submit_start_cycle = UdmaDetailedProfileStart<Profile>();
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoCqeConfig>(hidden_destination, hidden_source,
                    udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), route_dst_rank, qp_idx, EVENT_ID0);
                if constexpr (Profile) {
                    ++wqe_submit_packets;
                }
                if constexpr (Profile && kEnableDetailedProfile) {
                    wqe_submit_cycles += AscendC::GetSystemCycle() - wqe_submit_start_cycle;
                }
            }
        }

        // 标量路径沿用相同 completion SO 和独立 credit 两阶段同步。
        uint64_t sync_start_cycle = UdmaDetailedProfileStart<Profile>();
        CompleteTokenScatterPeerWithSignal(group, dst_rank,
            current_rank, world_size, group_rank_index, current_rank_index,
            magic, active_qp_count, enable_strict_group_sync, sync_buffer, group_sync_buffer,
            udma_wqe_buffer, local_copy_buffer);
        UdmaDetailedProfileAccumulate<Profile>(sync_start_cycle, sync_cycles);
    }
    return transferred_bytes;
}

// 每个 SIMT thread 负责冲突窗口中的一个 weight，并直接写入目标 rank 的最终输出。
__simt_vf__ __launch_bounds__(kWeightSimtThreadCount) inline void
DispatchScatterWeightsSimtVf(__gm__ float *weights, __gm__ int32_t *encoded_destinations,
    __gm__ float *weight_window, uint32_t route_begin, uint32_t local_route_count,
    uint32_t route_count, uint32_t route_count_is_power_of_two, uint32_t route_shift,
    uint32_t first_group)
{
    const uint32_t thread_index = static_cast<uint32_t>(threadIdx.x);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    // 线程按 512B group 轮转，保持不同 rank/AIV 对目标 GM 冲突窗口的错峰顺序。
    for (uint32_t group_order = 0; group_order < local_group_count; ++group_order) {
        uint32_t group_index = first_group + group_order;
        // group 序号超过本地范围后从头继续。
        if (group_index >= local_group_count) {
            group_index -= local_group_count;
        }
        const uint32_t local_route_index = group_index * kWeightsPerGmConflictGroup + thread_index;
        // 尾部不足 128 条 route 时，空闲线程不访问输入和输出。
        if (local_route_index >= local_route_count) {
            continue;
        }

        const uint32_t route_index = route_begin + local_route_index;
        const uint32_t encoded_bits = static_cast<uint32_t>(encoded_destinations[route_index]);
        const uint32_t sign_mask = 0U - (encoded_bits >> 31U);
        const uint32_t flat_destination = encoded_bits ^ sign_mask;
        uint32_t destination_rank = 0;
        uint32_t destination_local_offset = 0;
        // 2 次幂 route_count 使用移位解码，其他规模保留除法语义。
        if (route_count_is_power_of_two != 0U) {
            destination_rank = flat_destination >> route_shift;
            destination_local_offset = flat_destination & (route_count - 1U);
        } else {
            destination_rank = flat_destination / route_count;
            destination_local_offset = flat_destination - destination_rank * route_count;
        }

        // dst 全局唯一，不需要 atomic；self rank 也走同一条 SIMT p 路径。
        ::simt::aclshmem_float_p(weight_window + destination_local_offset, weights[route_index],
            static_cast<int32_t>(destination_rank));
    }
    // 每个 thread 在 VF 返回前完成自己的远端 store fence。
    asc_threadfence();
}

// 每个 AIV 只启动一次 VF，128 个 thread 以 group-stride 覆盖本核的完整 route 范围。
template <bool Profile>
__aicore__ inline uint64_t DispatchScatterWeightsSimt(GM_ADDR weights_gm, GM_ADDR dst_gm,
    GM_ADDR weights_buf_gm, int64_t route_count, int64_t nvs_slots,
    int64_t aiv_index, int64_t aiv_count)
{
    // 非法 AIV 序号和空输入不进入分片及取模流程。
    if (route_count <= 0 || aiv_count <= 0 || aiv_index < 0 || aiv_index >= aiv_count) {
        return 0;
    }

    int64_t route_begin = 0;
    int64_t route_end = 0;
    DispatchSplitWeightRange(route_count, aiv_count, aiv_index, route_begin, route_end);
    // route group 少于 AIV 数时，部分 AIV 没有工作。
    if (route_begin >= route_end) {
        return 0;
    }

    // 移位解码语义挂在 nvs_slots（容量步长）上；route_count 只是行走边界。
    const uint32_t nvs_slots_u32 = static_cast<uint32_t>(nvs_slots);
    const uint32_t route_count_is_power_of_two =
        (nvs_slots_u32 & (nvs_slots_u32 - 1U)) == 0U ? 1U : 0U;
    uint32_t route_shift = 0;
    // 2 次幂 route_count 预先计算移位量，避免每条 SIMT 线程重复计算。
    if (route_count_is_power_of_two != 0U) {
        for (uint32_t value = nvs_slots_u32; value > 1U; value >>= 1U) {
            ++route_shift;
        }
    }

    __gm__ float *weights = reinterpret_cast<__gm__ float *>(weights_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    __gm__ float *weight_window = reinterpret_cast<__gm__ float *>(weights_buf_gm);
    const int32_t current_rank = aclshmem_my_pe();
    const uint32_t route_begin_u32 = static_cast<uint32_t>(route_begin);
    const uint32_t local_route_count = static_cast<uint32_t>(route_end - route_begin);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    const uint32_t first_group =
        (static_cast<uint32_t>(current_rank) + static_cast<uint32_t>(aiv_index)) % local_group_count;

    asc_vf_call<DispatchScatterWeightsSimtVf>(
        dim3(kWeightSimtThreadCount), weights, encoded_destinations, weight_window,
        route_begin_u32, local_route_count, nvs_slots_u32, route_count_is_power_of_two,
        route_shift, first_group);

    // Scalar 等待 VF 完成，并确保 SIMT GM store 对后续跨 PE barrier 可见。
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // 普通 kernel 不生成 Profile 数据量统计代码。
    if constexpr (Profile) {
        return static_cast<uint64_t>(local_route_count) * sizeof(float);
    }
    return 0;
}

// 第三阶段函数：直接在本 rank 的 symmetric hidden 输出上按 plan 展开 duplicate hidden。
// 用 hidden_stage 双缓冲批量搬运 primary 行，再逐 duplicate 写回 GM，替代逐 tile 的
// CopyLocalBytes 往返。
__aicore__ inline void DispatchEpilogue(GM_ADDR hidden_buf_gm, GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm, GM_ADDR dup_counts_gm, int64_t route_count, int64_t hidden_dim,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &mte_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    const int64_t hidden_row_bytes = hidden_dim * sizeof(DataType);
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int64_t aiv_count = AscendC::GetBlockNum();
    __gm__ int32_t *duplicate_groups = reinterpret_cast<__gm__ int32_t *>(dup_groups_gm);
    __gm__ int32_t *duplicate_local_offsets = reinterpret_cast<__gm__ int32_t *>(dup_loffs_gm);
    __gm__ int32_t *duplicate_counts = reinterpret_cast<__gm__ int32_t *>(dup_counts_gm);
    int64_t number_of_groups = duplicate_counts[0];
    int64_t number_of_duplicate_offsets = duplicate_counts[1];
    if (number_of_groups <= 0 || number_of_duplicate_offsets <= 0) {
        return;
    }
    if (number_of_groups > route_count) {
        number_of_groups = route_count;
    }
    if (number_of_duplicate_offsets > route_count) {
        number_of_duplicate_offsets = route_count;
    }

    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(number_of_groups, aiv_count, aiv_index, group_begin, group_end);
    if (group_begin >= group_end) {
        return;
    }

    AscendC::LocalTensor<int32_t> group_stage = mte_buffer.Get<int32_t>();
    AscendC::LocalTensor<int32_t> loff_stage = local_copy_buffer.Get<int32_t>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t hidden_stage_index = 0;

    for (int64_t tile_begin = group_begin; tile_begin < group_end;) {
        int64_t tile_count = group_end - tile_begin;
        if (tile_count > static_cast<int64_t>(kDuplicateGroupsPerTile)) {
            tile_count = kDuplicateGroupsPerTile;
        }
        CopyGmInt32ToUb(group_stage,
            duplicate_groups + tile_begin * kDuplicateGroupFields,
            static_cast<uint32_t>(tile_count * kDuplicateGroupFields));

        int64_t loff_span_begin = number_of_duplicate_offsets;
        int64_t loff_span_end = 0;
        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);
            int64_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (primary_local_offset < 0 || duplicate_list_begin < 0 || duplicate_count <= 0 ||
                primary_local_offset >= route_count || duplicate_list_begin >= number_of_duplicate_offsets) {
                continue;
            }
            const int64_t available_duplicates = number_of_duplicate_offsets - duplicate_list_begin;
            if (duplicate_count > available_duplicates) {
                duplicate_count = available_duplicates;
            }
            if (duplicate_list_begin < loff_span_begin) {
                loff_span_begin = duplicate_list_begin;
            }
            const int64_t duplicate_list_end = duplicate_list_begin + duplicate_count;
            if (duplicate_list_end > loff_span_end) {
                loff_span_end = duplicate_list_end;
            }
        }

        const int64_t loff_span = loff_span_end > loff_span_begin ?
            loff_span_end - loff_span_begin : 0;
        const bool stage_duplicate_offsets = loff_span > 0 &&
            loff_span <= static_cast<int64_t>(kDuplicateLoffStagingBytes / sizeof(int32_t));
        if (stage_duplicate_offsets) {
            CopyGmInt32ToUb(loff_stage, duplicate_local_offsets + loff_span_begin,
                static_cast<uint32_t>(loff_span));
        }

        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);
            int64_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (primary_local_offset < 0 || duplicate_list_begin < 0 || duplicate_count <= 0 ||
                primary_local_offset >= route_count || duplicate_list_begin >= number_of_duplicate_offsets) {
                continue;
            }
            const int64_t available_duplicates = number_of_duplicate_offsets - duplicate_list_begin;
            if (duplicate_count > available_duplicates) {
                duplicate_count = available_duplicates;
            }

            GM_ADDR primary_hidden_row =
                hidden_buf_gm + static_cast<int64_t>(primary_local_offset) * hidden_row_bytes;
            for (int64_t hidden_offset_bytes = 0; hidden_offset_bytes < hidden_row_bytes;
                hidden_offset_bytes += kDuplicateHiddenStageBytes) {
                int64_t current_hidden_bytes = hidden_row_bytes - hidden_offset_bytes;
                if (current_hidden_bytes > static_cast<int64_t>(kDuplicateHiddenStageBytes)) {
                    current_hidden_bytes = kDuplicateHiddenStageBytes;
                }
                const AscendC::TEventID event_id = hidden_stage_index == 0 ? EVENT_ID0 : EVENT_ID1;
                AscendC::LocalTensor<uint8_t> hidden_stage = slot_select_buffer.GetWithOffset<uint8_t>(
                    kDuplicateHiddenStageBytes, hidden_stage_index * kDuplicateHiddenStageBytes);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                CopyGmBytesToUb(hidden_stage, primary_hidden_row + hidden_offset_bytes,
                    static_cast<uint32_t>(current_hidden_bytes), event_id);

                for (int64_t duplicate_index = 0; duplicate_index < duplicate_count; ++duplicate_index) {
                    const int64_t loff_index = duplicate_list_begin + duplicate_index;
                    const int32_t duplicate_local_offset = stage_duplicate_offsets ?
                        loff_stage.GetValue(static_cast<uint32_t>(loff_index - loff_span_begin)) :
                        duplicate_local_offsets[loff_index];
                    if (duplicate_local_offset < 0 || duplicate_local_offset >= route_count) {
                        continue;
                    }
                    GM_ADDR duplicate_hidden_chunk = hidden_buf_gm +
                        static_cast<int64_t>(duplicate_local_offset) * hidden_row_bytes + hidden_offset_bytes;
                    IssueUbBytesToGm(duplicate_hidden_chunk, hidden_stage,
                        static_cast<uint32_t>(current_hidden_bytes));
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                hidden_stage_index ^= 1U;
            }
        }

        tile_begin += tile_count;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace DispatchMoonep

// ============================================================
// Dispatch kernel body —— 模板参数 bool Profile 控制计时（参考 ascend-moonep-timing
// 分支 UBMEM 版 MoonEPDispatchKernelImpl）。一次编译同时产出两个 extern entry：
//   moonep_dispatch_udma_kernel         (Profile=false)
//   moonep_dispatch_udma_profile_kernel (Profile=true)
// ============================================================

template <bool Profile, bool FusedMxfp8 = false>
__forceinline__ __aicore__ void MoonEPDispatchUdmaKernelImpl(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    GM_ADDR profile_cycles_gm,   // int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]，仅 profile kernel 使用
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic,
    GM_ADDR mxfp8_input = nullptr,
    GM_ADDR mxfp8_input_scales = nullptr,
    GM_ADDR mxfp8_output = nullptr,
    GM_ADDR mxfp8_output_scales = nullptr,
    GM_ADDR mxfp8_row_bound = nullptr)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (hidden_gm == nullptr || weights_gm == nullptr || dst_gm == nullptr ||
            (!FusedMxfp8 && (dup_groups_gm == nullptr || dup_loffs_gm == nullptr || dup_counts_gm == nullptr)) ||
            hidden_buf_gm == nullptr || weights_buf_gm == nullptr ||
            sync_buffer_gm == nullptr) {
            return;
        }

        // Row bound follows the real (pre-pad) token count when provided
        // (legacy: S); the symmetric chunk geometry is derived inside the
        // scatter helpers from the dst encoding, not from this count.
        const int64_t num_tokens = tiling.num_valid_tokens != 0
            ? static_cast<int64_t>(tiling.num_valid_tokens)
            : static_cast<int64_t>(tiling.S);
        const int64_t hidden_dim = static_cast<int64_t>(tiling.H);
        const int64_t num_topk = static_cast<int64_t>(tiling.K);
        const uint32_t with_weights = tiling.with_weights;

        // route_count = num_tokens * num_topk 参与后续除法/取模，启动前保证为正，避免除零。
        if (num_tokens <= 0 || hidden_dim <= 0 || num_topk <= 0) {
            return;
        }

        __gm__ aclshmemi_aiv_udma_info_t* udma_info = aclshmemi_udma_qp_info_fetch();
        const uint32_t qp_num = udma_info->qp_num;
        const uint32_t active_qp_count = tiling.udma_dispatch_qp_count != 0U
            ? tiling.udma_dispatch_qp_count
            : ((qp_num >= 1U && qp_num < DispatchMoonep::kMaxActiveUdmaQpCount) ? qp_num :
               (qp_num == DispatchMoonep::kMaxCreatedUdmaQpCount) ? DispatchMoonep::kMaxActiveUdmaQpCount : 0U);
        if (tiling.udma_dispatch_qp_count != 0U &&
            !((qp_num == 3U && active_qp_count == 2U) ||
              (qp_num == 6U && active_qp_count == 4U))) {
            aclshmemi_kernel_abort("Invalid isolated dispatch QP layout: total=%u active=%u\n",
                                  qp_num, active_qp_count);
            return;
        }

        const int32_t world_size = aclshmem_n_pes();
        const int64_t aiv_count = AscendC::GetBlockNum();
        const int64_t aiv_index = AscendC::GetBlockIdx();
        // 小于 16P 时全部 rank 使用一个 group，其余规模按 16 卡 group 拆分。
        if (!DispatchMoonep::CanUseGroupFlowControl(world_size, aiv_count) ||
            active_qp_count == 0U || active_qp_count > DispatchMoonep::kMaxActiveUdmaQpCount) {
            return;
        }
        const int64_t token_aiv_count = DispatchMoonep::GetDispatchGroupWidth(world_size);
        const bool token_worker = aiv_index < token_aiv_count;
        const bool weight_worker = !token_worker;
        const int64_t weight_aiv_index = aiv_index - token_aiv_count;
        const int64_t weight_aiv_count = aiv_count - token_aiv_count;

        // Profile=true 时统计各阶段耗时与数据量，结果写入 GM profile buffer；
        // Profile=false 时 UdmaProfileStart<Profile>() 编译为常量 0，零开销。
        const uint64_t operator_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECOUT> udma_wqe_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> mte_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> local_copy_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> slot_select_buffer;
        pipe.InitBuffer(udma_wqe_buffer, DispatchMoonep::kUdmaWqeScratchBytes);
        pipe.InitBuffer(mte_buffer, DispatchMoonep::kMteUbBytes);
        pipe.InitBuffer(local_copy_buffer, DispatchMoonep::kLocalCopyTileBytes);
        pipe.InitBuffer(slot_select_buffer, DispatchMoonep::kSlotSelectUbBytes);
        __ubuf__ uint8_t *udma_wqe =
            reinterpret_cast<__ubuf__ uint8_t *>(udma_wqe_buffer.Get<uint8_t>().GetPhyAddr());

        const int64_t route_count = num_tokens * num_topk;
        // dst 解码步长始终来自容量 S（chunk 几何）；num_tokens 可能是真实 T。
        const int64_t nvs_slots =
            static_cast<int64_t>(tiling.S) * num_topk;

        using namespace ascend_moonep::mxfp8;
        static_assert(kBufferSlots * kMaxPacketBytes <= DispatchMoonep::kSlotSelectUbBytes);
        const uint32_t logical_hidden = FusedMxfp8
            ? LogicalHidden(static_cast<uint32_t>(hidden_dim) * 2U) : 0U;
        if constexpr (FusedMxfp8) {
            // UDMA reads a contiguous GM source. Pack once per token before the
            // existing input-ready barrier makes every packed row visible.
            CopyRows<true>(slot_select_buffer.Get<uint8_t>(),
                           mxfp8_input, mxfp8_input_scales, hidden_gm,
                           static_cast<uint32_t>(num_tokens), logical_hidden,
                           static_cast<uint32_t>(aiv_count));
        }
        // 等待全部 rank 准备好普通 GM 输入和本地 symmetric window。
        aclshmemx_sync_vec_all();

        // Scatter 步骤 1：前 16 个 AIV 聚合下发 Token，后 16 个非 Token AIV 保留给 Weight。
        uint64_t token_wqe_submit_cycles = 0;
        uint64_t token_wqe_submit_packets = 0;
        uint64_t token_sync_cycles = 0;
        const uint64_t token_scatter_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        uint64_t token_scatter_bytes = 0;
        if (token_worker) {
            token_scatter_bytes = DispatchMoonep::DispatchScatterToken<Profile>(
                hidden_gm, dst_gm, hidden_buf_gm, sync_buffer_gm,
                num_tokens, hidden_dim, num_topk, nvs_slots, magic, active_qp_count,
                token_wqe_submit_cycles, token_wqe_submit_packets, token_sync_cycles,
                udma_wqe, local_copy_buffer, slot_select_buffer);
        }
        const uint64_t token_scatter_end_cycle = token_worker ?
            DispatchMoonep::UdmaProfileStart<Profile>() : token_scatter_start_cycle;

        // 串行模式先汇合 Token；默认并行模式让后 16 个 AIV 直接进入 Weight。
        if constexpr (!DispatchMoonep::kEnableParallelTokenWeight) {
            aclshmemx_sync_vec_all();
        }

        // Scatter 步骤 2：只由非 Token AIV 执行 SIMT Weight，128P 下固定为后 16 个 AIV。
        const uint64_t weight_scatter_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        uint64_t weight_scatter_bytes = 0;
        if (weight_worker && with_weights != 0) {
            weight_scatter_bytes = DispatchMoonep::DispatchScatterWeightsSimt<Profile>(
                weights_gm, dst_gm, weights_buf_gm,
                route_count, nvs_slots, weight_aiv_index, weight_aiv_count);
        }
        const uint64_t weight_scatter_end_cycle = weight_worker ?
            DispatchMoonep::UdmaProfileStart<Profile>() : weight_scatter_start_cycle;

        // 并行模式在这里汇合 Token/Weight；串行模式汇合 Weight 和空闲的 Token AIV。
        aclshmemx_sync_vec_all();

        // Scatter 步骤 3：所有远端输出可见后，在本 rank 的 Hidden window 内展开 duplicate。
        const uint64_t duplicate_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        if (!FusedMxfp8 || (dup_groups_gm != nullptr && dup_loffs_gm != nullptr && dup_counts_gm != nullptr)) {
            DispatchMoonep::DispatchEpilogue(
                hidden_buf_gm, dup_groups_gm, dup_loffs_gm, dup_counts_gm,
                nvs_slots, hidden_dim,
                mte_buffer, local_copy_buffer, slot_select_buffer);
        }
        const uint64_t duplicate_end_cycle = DispatchMoonep::UdmaProfileStart<Profile>();

        // 所有 rank 完成普通 GM 输出后一起退出，Host 不承担 phase 同步。
        aclshmemx_sync_vec_all();
        if constexpr (FusedMxfp8) {
            CopyRows<false>(slot_select_buffer.Get<uint8_t>(),
                            mxfp8_output, mxfp8_output_scales, hidden_buf_gm,
                            BoundedRows(static_cast<uint32_t>(nvs_slots), mxfp8_row_bound),
                            logical_hidden, static_cast<uint32_t>(aiv_count));
        }
        const uint64_t operator_end_cycle = DispatchMoonep::UdmaProfileStart<Profile>();

        if constexpr (Profile) {
            // 各阶段周期数与数据量先写 UB，再经 MTE3 DataCopy 下发 GM，最后
            // PipeBarrier 等 MTE3 完成，保证 host 可见。直接 __gm__ 标量写不走
            // pipe，PipeBarrier/dcci 无法保证其落盘，会导致 host 读回 -1 哨兵。
            AscendC::LocalTensor<int64_t> profile_ub = local_copy_buffer.Get<int64_t>();
            profile_ub.SetValue(0, static_cast<int64_t>(operator_end_cycle - operator_start_cycle));
            profile_ub.SetValue(1, static_cast<int64_t>(token_scatter_end_cycle - token_scatter_start_cycle));
            profile_ub.SetValue(2, static_cast<int64_t>(token_wqe_submit_cycles));
            profile_ub.SetValue(3, static_cast<int64_t>(token_sync_cycles));
            profile_ub.SetValue(4, static_cast<int64_t>(token_scatter_bytes));
            profile_ub.SetValue(5, static_cast<int64_t>(token_wqe_submit_packets));
            profile_ub.SetValue(
                6, static_cast<int64_t>(weight_scatter_end_cycle - weight_scatter_start_cycle));
            profile_ub.SetValue(7, static_cast<int64_t>(weight_scatter_bytes));
            profile_ub.SetValue(8, static_cast<int64_t>(duplicate_end_cycle - duplicate_start_cycle));

            // 一行 9 个 int64 = 72 字节，简单 DataCopy 的 32B 粒度会丢掉最后一个
            // 字段；复用 IssueUbBytesToGm 的 DataCopyPad 按字节下发，再用
            // PipeBarrier 等 MTE3 完成，保证 host 读到完整 9 个字段。
            DispatchMoonep::IssueUbBytesToGm(
                profile_cycles_gm +
                    static_cast<uint64_t>(AscendC::GetBlockIdx()) *
                        ascend_moonep::kMoonEPDispatchUdmaProfileFields * sizeof(int64_t),
                profile_ub.ReinterpretCast<uint8_t>(),
                static_cast<uint32_t>(
                    ascend_moonep::kMoonEPDispatchUdmaProfileFields * sizeof(int64_t)));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================
// AscendC kernel entry points —— template<Profile> 两个实例化
// ============================================================

#if defined(MOONEP_OPP_KERNEL)
__aicore__ inline void
#else
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
#endif
moonep_dispatch_udma_kernel(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic)
{
    MoonEPDispatchUdmaKernelImpl<false>(
        hidden_gm, weights_gm, dst_gm,
        dup_groups_gm, dup_loffs_gm, dup_counts_gm,
        hidden_buf_gm, weights_buf_gm, sync_buffer_gm,
        hidden_buf_gm,   // dummy profile_cycles_gm: Profile=false 时永不解引用
        tiling, magic);
}

#if defined(MOONEP_OPP_KERNEL)
__aicore__ inline void
#else
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
#endif
moonep_dispatch_udma_profile_kernel(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    GM_ADDR profile_cycles_gm,   // int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic)
{
    MoonEPDispatchUdmaKernelImpl<true>(
        hidden_gm, weights_gm, dst_gm,
        dup_groups_gm, dup_loffs_gm, dup_counts_gm,
        hidden_buf_gm, weights_buf_gm, sync_buffer_gm,
        profile_cycles_gm,
        tiling, magic);
}

// ============================================================
// Host-side launcher (C-linkage, matches launch.h ABI)
// ============================================================

#if !defined(MOONEP_OPP_KERNEL)
extern "C" __attribute__((visibility("default")))
void moonep_dispatch_udma_kernel_do(
    void* stream,
    uint8_t* hidden_sh,
    uint8_t* route_weights,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_buf,
    uint8_t* weights_buf,
    uint8_t* sync_buffer,
    uint8_t* tiling_host,
    uint64_t magic)
{
    auto* td = reinterpret_cast<ascend_moonep::MoonEPDispatchTilingData*>(tiling_host);

    // 固定启动 32 AIV：前 group_width 个执行 Token，其余 AIV 独立执行 Weight。
    const uint32_t block_dim = ascend_moonep::kMoonEPAivNum;
    moonep_dispatch_udma_kernel<<<block_dim, nullptr, stream>>>(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        weights_buf,
        sync_buffer,
        *td,
        magic);
}
#endif

// Profile kernel launcher —— 与普通版本差异仅为多一个 profile_cycles 输出缓冲
// （int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]），供 Host 侧读取
// 各 AIV 的阶段周期数与数据量。参考 timing 分支 moonep_dispatch_profile_kernel_do。
#if !defined(MOONEP_OPP_KERNEL)
extern "C" __attribute__((visibility("default")))
void moonep_dispatch_udma_profile_kernel_do(
    void* stream,
    uint8_t* hidden_sh,
    uint8_t* route_weights,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_buf,
    uint8_t* weights_buf,
    uint8_t* sync_buffer,
    uint8_t* profile_cycles,
    uint8_t* tiling_host,
    uint64_t magic)
{
    auto* td = reinterpret_cast<ascend_moonep::MoonEPDispatchTilingData*>(tiling_host);

    const uint32_t block_dim = ascend_moonep::kMoonEPAivNum;
    moonep_dispatch_udma_profile_kernel<<<block_dim, nullptr, stream>>>(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        weights_buf,
        sync_buffer,
        profile_cycles,
        *td,
        magic);
}
#endif

#if defined(MOONEP_OPP_KERNEL)
__aicore__ inline void
#else
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
#endif
moonep_dispatch_mxfp8_udma_kernel(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR output, GM_ADDR output_scales, GM_ADDR row_bound,
    GM_ADDR packed_input, GM_ADDR weights, GM_ADDR dst, GM_ADDR dup_groups, GM_ADDR dup_loffs,
    GM_ADDR dup_counts, GM_ADDR hidden_buf, GM_ADDR weights_buf,
    GM_ADDR sync_buffer, ascend_moonep::MoonEPDispatchTilingData tiling, uint64_t magic) {
    MoonEPDispatchUdmaKernelImpl<false, true>(
        packed_input, weights, dst, dup_groups, dup_loffs, dup_counts,
        hidden_buf, weights_buf, sync_buffer, nullptr, tiling, magic,
        input, input_scales, output, output_scales, row_bound);
}

#if !defined(MOONEP_OPP_KERNEL)
extern "C" __attribute__((visibility("default"))) void moonep_dispatch_mxfp8_udma_kernel_do(
    void* stream, uint8_t* input, uint8_t* input_scales, uint8_t* output, uint8_t* output_scales,
    uint8_t* row_bound, uint8_t* packed_input, uint8_t* weights, uint8_t* dst, uint8_t* dup_groups,
    uint8_t* dup_loffs, uint8_t* dup_counts, uint8_t* hidden_buf, uint8_t* weights_buf,
    uint8_t* sync_buffer, uint8_t* tiling_host, uint64_t magic) {
    const auto* td = reinterpret_cast<ascend_moonep::MoonEPDispatchTilingData*>(tiling_host);
    moonep_dispatch_mxfp8_udma_kernel<<<ascend_moonep::kMoonEPAivNum, nullptr, stream>>>(
        input, input_scales, output, output_scales, row_bound, packed_input, weights, dst,
        dup_groups, dup_loffs, dup_counts, hidden_buf, weights_buf, sync_buffer, *td, magic);
}
#endif
