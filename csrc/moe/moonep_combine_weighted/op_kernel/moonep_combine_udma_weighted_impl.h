#pragma once

// Ascend950 UDMA weighted Combine gathers BF16 expert outputs via two QPs.
// The kernel normalizes alias destinations, stages remote rows in local memory,
// and applies source-rank FP32 route weights before writing BF16 token outputs.

#include "kernel_operator.h"
#include "ascend_moonep/kernels/types.h"
#include "shmem.h"
#include "moonep_combine_reduce.h"

using namespace AscendC;

using bf16_t = bfloat16_t;

#define MOONEP_UDMA_CQE_DEBUG 0
#define MOONEP_UDMA_PROFILE_STATISTIC 0
static constexpr uint32_t kCombineAivNum =
    ascend_moonep::kMoonEPAivNum;
static constexpr uint32_t kCombineUdmaQpNum =
    ascend_moonep::kMoonEPUdmaCombineQpCount;
static_assert(kCombineUdmaQpNum == 2,
              "MoonEP weighted UDMA GET assignment requires exactly two QPs");
static constexpr uint32_t kCombineMaxDataCopyPadBytes = 65504;
// Group credit caps the readers admitted by each source, so restore dispatch's
// 128-WQE doorbell batch without recreating the unbounded cross-node fan-in.
static constexpr uint32_t kCombineUdmaWqeBatchSize = 128;
static constexpr uint32_t kCombineUdmaWqeBytes = 64;
static constexpr uint32_t kCombineUdmaStagingBytes =
    kCombineUdmaWqeBatchSize * kCombineUdmaWqeBytes;
// Keep the grouped protocol aligned with dispatch: at most 16 readers are
// admitted per source in one group.
static constexpr uint32_t kCombineMaxGroupWidth = 16;
static constexpr uint32_t kCombineGroupSignalBytes = 512;
static constexpr uint32_t kCombineGroupSignalSlots = 2;
static constexpr uint32_t kCombineGrantSignalSlot = 0;
static constexpr uint32_t kCombineDoneSignalSlot = 1;
static constexpr uint64_t kCombineGroupMagicPrefix = 0x434F4D4200000000ULL;
// Match Dispatch vector selection granularity. Queue staging follows the selection buffers.
static constexpr uint32_t kCombineSlotChunkCount = 8192;
static constexpr uint32_t kCombineVectorSlotSelectCountAlign = 64;
static constexpr uint32_t kCombineSlotTensorBytes =
    kCombineSlotChunkCount * sizeof(int32_t);
static constexpr uint32_t kCombineSlotMaskBytes =
    ((kCombineSlotChunkCount / 8U + 31U) / 32U) * 32U;
static constexpr uint32_t kCombineSlotSelectBytes =
    4U * kCombineSlotTensorBytes + kCombineSlotMaskBytes;
// The reducer reuses the slot-selection and queue staging space after quiet.
static constexpr uint32_t kCombineUdmaStagingOffset = kCombineSlotSelectBytes;
static constexpr uint32_t kCombineUbBytes = kCombineUdmaStagingOffset + kCombineUdmaStagingBytes;
// Keep each AIV's bandwidth and phase counters on a separate 64-byte line.
static constexpr uint32_t kCombineBandwidthStatsStride =
    64U / sizeof(int64_t);
static constexpr float kCombineCyclesPerMicrosecond = 1000.0F;
static constexpr uint32_t kCombineStatHiddenBytes = 0U;
static constexpr uint32_t kCombineStatGatherCycles = 1U;
static constexpr uint32_t kCombineStatHiddenSubmitCycles = 2U;
static constexpr uint32_t kCombineStatFinalSyncCycles = 7U;
static_assert(kCombineBandwidthStatsStride > kCombineStatFinalSyncCycles,
              "MoonEP combine profile counters must fit one cache line");

struct CombineGatherResult {
    uint64_t hidden_bytes;
#if MOONEP_UDMA_PROFILE_STATISTIC
    uint64_t hidden_submit_cycles;
    uint64_t final_sync_cycles;
#endif
};
static_assert(kCombineUdmaStagingBytes >= ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE,
              "MoonEP aggregate WQE staging must satisfy SHMEM's minimum size");
__forceinline__ __aicore__ void CombineSplitRange(
    uint32_t total,
    uint32_t parts,
    uint32_t part_idx,
    uint32_t& start,
    uint32_t& end) {
    if (total == 0 || parts == 0 || part_idx >= parts) {
        start = 0;
        end = 0;
        return;
    }
    uint32_t base = total / parts;
    uint32_t rem = total - base * parts;
    start = part_idx * base + ((part_idx < rem) ? part_idx : rem);
    end = start + base + ((part_idx < rem) ? 1U : 0U);
}

// Match dispatch's 6:2 CLOS port ratio: each four route chunks use
// QP0, QP0, QP0, and QP1. A single AIV owns both QPs for a remote PE.
__forceinline__ __aicore__ uint32_t CombineGetChunkQpIndex(
    uint32_t chunk_index) {
    return chunk_index % 4U == 3U ? 1U : 0U;
}

__forceinline__ __aicore__ uint32_t CombineGetGroupWidth(uint32_t world_size) {
    return world_size < kCombineMaxGroupWidth
        ? world_size
        : kCombineMaxGroupWidth;
}

__forceinline__ __aicore__ uint32_t CombineGetGroupRankIndex(
    uint32_t rank,
    uint32_t world_size) {
    const uint32_t half_world_size = world_size / 2U;
    const uint32_t half_group_width = CombineGetGroupWidth(world_size) / 2U;
    return rank / half_world_size * half_group_width +
        rank % half_group_width;
}

// Same balanced rank permutation as dispatch: each group contains half of its
// peers from each node half. For R=16/group_width=8, every phase therefore has
// four local-half and four remote-half peers.
__forceinline__ __aicore__ uint32_t CombineGetGroupSourceRank(
    uint32_t rank,
    uint32_t world_size,
    uint32_t group,
    uint32_t group_rank_index) {
    const uint32_t half_world_size = world_size / 2U;
    const uint32_t group_width = CombineGetGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2U;
    const uint32_t group_count = world_size / group_width;
    const uint32_t rank_group =
        rank % half_world_size / half_group_width;
    const uint32_t source_group = (rank_group + group) % group_count;
    return group_rank_index / half_group_width * half_world_size +
        source_group * half_group_width +
        group_rank_index % half_group_width;
}

// Inverse of CombineGetGroupSourceRank: reader_rank GETs from rank in group.
__forceinline__ __aicore__ uint32_t CombineGetGroupReaderRank(
    uint32_t rank,
    uint32_t world_size,
    uint32_t group,
    uint32_t group_rank_index) {
    const uint32_t half_world_size = world_size / 2U;
    const uint32_t group_width = CombineGetGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2U;
    const uint32_t group_count = world_size / group_width;
    const uint32_t rank_group =
        rank % half_world_size / half_group_width;
    const uint32_t reader_group =
        (rank_group + group_count - group % group_count) % group_count;
    return group_rank_index / half_group_width * half_world_size +
        reader_group * half_group_width +
        group_rank_index % half_group_width;
}

__forceinline__ __aicore__ __gm__ uint64_t* CombineGetGroupSignal(
    __gm__ uint8_t* sync_buffer,
    uint32_t publisher_rank,
    uint32_t receiver_group_rank_index,
    uint32_t signal_slot) {
    const uint64_t rank_stride =
        static_cast<uint64_t>(kCombineMaxGroupWidth) *
        kCombineGroupSignalSlots * kCombineGroupSignalBytes;
    const uint64_t receiver_stride =
        static_cast<uint64_t>(kCombineGroupSignalSlots) *
        kCombineGroupSignalBytes;
    return reinterpret_cast<__gm__ uint64_t*>(
        sync_buffer + static_cast<uint64_t>(publisher_rank) * rank_stride +
        static_cast<uint64_t>(receiver_group_rank_index) * receiver_stride +
        static_cast<uint64_t>(signal_slot) * kCombineGroupSignalBytes);
}

__forceinline__ __aicore__ uint64_t CombineGetGroupToken(
    uint64_t invocation_magic,
    uint32_t group,
    uint32_t group_count) {
    return kCombineGroupMagicPrefix |
        (invocation_magic * (static_cast<uint64_t>(group_count) + 1U) +
         group + 1U);
}

template <typename T>
__forceinline__ __aicore__ LocalTensor<T> CombineMakeUbTensor(
    LocalTensor<uint8_t> ub_base,
    uint32_t byte_offset,
    uint32_t elements) {
    LocalTensor<T> tensor = ub_base[byte_offset].template ReinterpretCast<T>();
    tensor.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    tensor.address_.dataLen = elements * sizeof(T);
    return tensor;
}

template <typename T>
__forceinline__ __aicore__ __ubuf__ T* CombineUbPtr(LocalTensor<T> ub) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(ub.address_.bufferAddr));
}

__forceinline__ __aicore__ void CombinePublishGroupSignal(
    LocalTensor<uint8_t> ub_base,
    __gm__ uint8_t* sync_buffer,
    uint32_t publisher_rank,
    uint32_t receiver_rank,
    uint32_t receiver_group_rank_index,
    uint32_t signal_slot,
    uint64_t token) {
    if (publisher_rank == receiver_rank) {
        return;
    }

    constexpr uint32_t word_count =
        kCombineGroupSignalBytes / sizeof(uint64_t);
    LocalTensor<uint64_t> signal_local = CombineMakeUbTensor<uint64_t>(
        ub_base, kCombineUdmaStagingOffset, word_count);
    for (uint32_t word = 0; word < word_count; ++word) {
        signal_local.SetValue(word, word == 0U ? token : 0U);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

    __gm__ uint64_t* local_signal = CombineGetGroupSignal(
        sync_buffer,
        publisher_rank,
        receiver_group_rank_index,
        signal_slot);
    __gm__ uint64_t* remote_signal = reinterpret_cast<__gm__ uint64_t*>(
        aclshmem_ptr(local_signal, static_cast<int32_t>(receiver_rank)));
    GlobalTensor<uint64_t> remote_signal_tensor;
    remote_signal_tensor.SetGlobalBuffer(remote_signal, word_count);
    DataCopy(remote_signal_tensor, signal_local, word_count);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__forceinline__ __aicore__ void CombineWaitGroupSignal(
    __gm__ uint8_t* sync_buffer,
    uint32_t publisher_rank,
    uint32_t receiver_rank,
    uint32_t receiver_group_rank_index,
    uint32_t signal_slot,
    uint64_t token) {
    if (publisher_rank == receiver_rank) {
        return;
    }
    aclshmem_uint64_wait_until(
        CombineGetGroupSignal(
            sync_buffer,
            publisher_rank,
            receiver_group_rank_index,
            signal_slot),
        ACLSHMEM_CMP_EQ,
        token);
}

template <typename T>
__forceinline__ __aicore__ void CombineCopyGmToUb(
    LocalTensor<T> ub,
    const __gm__ T* gm,
    uint32_t elements) {
    uint32_t total_bytes = elements * sizeof(T);
    if (total_bytes != 0 &&
        total_bytes <= kCombineMaxDataCopyPadBytes &&
        total_bytes % 32U == 0) {
        GlobalTensor<T> srcGM;
        srcGM.SetGlobalBuffer(const_cast<__gm__ T*>(gm), elements);
        DataCopy(ub, srcGM, elements);
        return;
    }

    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements = kCombineMaxDataCopyPadBytes / sizeof(T);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(T);
        GlobalTensor<T> srcGM;
        srcGM.SetGlobalBuffer(const_cast<__gm__ T*>(gm) + copied, chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(ub[copied], srcGM, cp, DataCopyPadParams{});
        copied += chunk_elements;
    }
}

__forceinline__ __aicore__ void CombineLocalAivBarrier() {
    // SHMEM's internal core barrier selects hardware SyncAll for MIX builds
    // and its soft AIV barrier otherwise.  Unlike barrier_all_vec this never
    // waits for a peer rank.
    aclshmemi_sync_core<true>();
}

__forceinline__ __aicore__ void CombineCopyGmToUbForScalar(
    LocalTensor<int32_t> ub,
    const __gm__ int32_t* gm,
    uint32_t elements) {
    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements =
            kCombineMaxDataCopyPadBytes / sizeof(int32_t);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(int32_t);
        GlobalTensor<int32_t> srcGM;
        srcGM.SetGlobalBuffer(
            const_cast<__gm__ int32_t*>(gm) + copied,
            chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(ub[copied], srcGM, cp, DataCopyPadParams{});
        copied += chunk_elements;
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

template <typename T>
__forceinline__ __aicore__ void CombineIssueUbToGm(
    __gm__ T* gm,
    LocalTensor<T> ub,
    uint32_t elements) {
    uint32_t total_bytes = elements * sizeof(T);
    if (total_bytes != 0 &&
        total_bytes <= kCombineMaxDataCopyPadBytes &&
        total_bytes % 32U == 0) {
        GlobalTensor<T> dstGM;
        dstGM.SetGlobalBuffer(gm, elements);
        DataCopy(dstGM, ub, elements);
        return;
    }

    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements = kCombineMaxDataCopyPadBytes / sizeof(T);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(T);
        GlobalTensor<T> dstGM;
        dstGM.SetGlobalBuffer(gm + copied, chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(dstGM, ub[copied], cp);
        copied += chunk_elements;
    }
}

__forceinline__ __aicore__ uint32_t CombineDecodeRank(
    int32_t dst_val,
    uint32_t NvS) {
    uint32_t raw_dst = dst_val >= 0
        ? static_cast<uint32_t>(dst_val)
        : static_cast<uint32_t>(-static_cast<int64_t>(dst_val) - 1);
    return raw_dst / NvS;
}

__forceinline__ __aicore__ uint32_t CombineDecodeLoff(
    int32_t dst_val,
    uint32_t NvS) {
    uint32_t raw_dst = dst_val >= 0
        ? static_cast<uint32_t>(dst_val)
        : static_cast<uint32_t>(-static_cast<int64_t>(dst_val) - 1);
    return raw_dst % NvS;
}

__forceinline__ __aicore__ bool CombineCanUseVectorSlotSelect(
    uint32_t route_count,
    uint32_t& slot_shift) {
    if (route_count == 0 ||
        (route_count & (route_count - 1U)) != 0) {
        return false;
    }
    slot_shift = 0;
    for (uint32_t value = route_count; value > 1U; value >>= 1U) {
        ++slot_shift;
    }
    return slot_shift <= 31U;
}

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// GET does not use the RO/SO ordering domains. Fence every aggregate WQE;
// deferred WQEs stay CQE-free and the final submit WQE publishes the CQE.
inline constexpr aclshmemx_udma_op_config_t
    kCombineUdmaOpConfigDeferFence{
        0U, 0U, 1U, ACLSHMEMX_UDMA_ODR_NO};
inline constexpr aclshmemx_udma_op_config_t
    kCombineUdmaOpConfigSubmitFence{
        1U, 0U, 1U, ACLSHMEMX_UDMA_ODR_NO};

template <typename T>
__forceinline__ __aicore__ void CombineUdmaGet(
    __gm__ T* local_dst,
    __gm__ T* symmetric_src,
    __ubuf__ uint8_t* wqe_staging,
    uint32_t elements,
    uint32_t dest_rank,
    uint32_t qp_idx) {
    aclshmemx_udma_qp_get_nbi<T, PIPE_MTE3>(
        local_dst,
        symmetric_src,
        reinterpret_cast<__ubuf__ T*>(wqe_staging),
        elements,
        static_cast<int32_t>(dest_rank),
        qp_idx,
        EVENT_ID0);
}

template <typename T>
__forceinline__ __aicore__ void CombineUdmaGet(
    __gm__ T* local_dst,
    __gm__ T* symmetric_src,
    __ubuf__ uint8_t* wqe_staging,
    uint32_t elements,
    uint32_t dest_rank,
    uint32_t qp_idx,
    aclshmemx_defer_t action) {
    aclshmemx_udma_qp_get_nbi<
        T, PIPE_MTE3, kCombineUdmaOpConfigDeferFence>(
        local_dst,
        symmetric_src,
        reinterpret_cast<__ubuf__ T*>(wqe_staging),
        elements,
        static_cast<int32_t>(dest_rank),
        qp_idx,
        EVENT_ID0,
        action);
}

template <typename T>
__forceinline__ __aicore__ void CombineUdmaGet(
    __gm__ T* local_dst,
    __gm__ T* symmetric_src,
    __ubuf__ uint8_t* wqe_staging,
    uint32_t elements,
    uint32_t dest_rank,
    uint32_t qp_idx,
    aclshmemx_submit_t action) {
    aclshmemx_udma_qp_get_nbi<
        T, PIPE_MTE3, kCombineUdmaOpConfigSubmitFence>(
        local_dst,
        symmetric_src,
        reinterpret_cast<__ubuf__ T*>(wqe_staging),
        elements,
        static_cast<int32_t>(dest_rank),
        qp_idx,
        EVENT_ID0,
        action);
}
#endif

template <typename HiddenT>
__aicore__ CombineGatherResult GatherToStagingPhase(
    LocalTensor<uint8_t> ub_base,
    __gm__ HiddenT* published_hidden,
    __gm__ uint8_t* sync_buffer,
    GM_ADDR workspace,
    const __gm__ int32_t* dst,
    uint32_t H,
    uint32_t R,
    uint32_t NvS,
    uint32_t route_count,
    uint64_t invocation_magic,
    uint32_t rank,
    uint32_t core_idx) {

    __gm__ HiddenT* gathered_hidden = reinterpret_cast<__gm__ HiddenT*>(
        workspace);
    __ubuf__ uint8_t* wqe_staging = reinterpret_cast<__ubuf__ uint8_t*>(
        CombineUbPtr(CombineMakeUbTensor<uint8_t>(
            ub_base, kCombineUdmaStagingOffset, kCombineUdmaStagingBytes)));

    CombineGatherResult result{};
    CombineLocalAivBarrier();
#if MOONEP_UDMA_PROFILE_STATISTIC
    const uint64_t hidden_submit_start_cycle = AscendC::GetSystemCycle();
#endif

    uint32_t slot_shift = 0;
    const bool use_vector_slot_select =
        CombineCanUseVectorSlotSelect(NvS, slot_shift);
    LocalTensor<int32_t> dstLocal = CombineMakeUbTensor<int32_t>(
        ub_base, 0, kCombineSlotChunkCount);
    LocalTensor<int32_t> dstRankLocal = CombineMakeUbTensor<int32_t>(
        ub_base, kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<int32_t> routeIndices = CombineMakeUbTensor<int32_t>(
        ub_base, 2U * kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<int32_t> selectedRouteIndices = CombineMakeUbTensor<int32_t>(
        ub_base, 3U * kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<uint8_t> compareMask = CombineMakeUbTensor<uint8_t>(
        ub_base, 4U * kCombineSlotTensorBytes, kCombineSlotMaskBytes);
    GlobalTensor<int32_t> dstGlobal;
    dstGlobal.SetGlobalBuffer(
        const_cast<__gm__ int32_t*>(dst), NvS);

    // Dispatch-style group ownership. The active AIV set is group_width, and
    // each active AIV owns one source PE (and both of its QPs) per group.
    const uint32_t group_width = CombineGetGroupWidth(R);
    const uint32_t group_count = R > 1U ? R / group_width : 0U;
    const uint32_t group_rank_index = core_idx % group_width;
    const uint32_t current_rank_index = R > 1U
        ? CombineGetGroupRankIndex(rank, R)
        : 0U;
    const bool reader_active = R > 1U && core_idx < group_width;
    uint64_t hidden_rows = 0;
    for (uint32_t group = 0; group < group_count && reader_active; ++group) {
        const uint32_t dest_rank = CombineGetGroupSourceRank(
            rank, R, group, group_rank_index);
        const uint32_t incoming_reader = CombineGetGroupReaderRank(
            rank, R, group, group_rank_index);
        const uint64_t group_token = CombineGetGroupToken(
            invocation_magic, group, group_count);

        // This rank is a source for incoming_reader while it is a reader of
        // dest_rank. Publish every grant before waiting, exactly dual to
        // dispatch's receiver-credit flow, so the phase cannot deadlock.
        CombinePublishGroupSignal(
            ub_base,
            sync_buffer,
            rank,
            incoming_reader,
            group_rank_index,
            kCombineGrantSignalSlot,
            group_token);
        CombineWaitGroupSignal(
            sync_buffer,
            dest_rank,
            rank,
            current_rank_index,
            kCombineGrantSignalSlot,
            group_token);

        // Self occupies one balanced group slot but does not consume UDMA.
        if (dest_rank != rank) {
        if (use_vector_slot_select) {
            // NvS is a power of two, so encoded rank is dst >> log2(NvS).
            // Negative duplicate encodings remain negative after the shift
            // and therefore cannot match the non-negative destination rank.
            for (uint32_t chunk_start = 0;
                 chunk_start < route_count;
                 chunk_start += kCombineSlotChunkCount) {
                const uint32_t chunk_index =
                    chunk_start / kCombineSlotChunkCount;
                const uint32_t qp_idx =
                    CombineGetChunkQpIndex(chunk_index);
                uint32_t chunk_count = route_count - chunk_start;
                if (chunk_count > kCombineSlotChunkCount) {
                    chunk_count = kCombineSlotChunkCount;
                }
                const uint32_t padded_count =
                    ((chunk_count + kCombineVectorSlotSelectCountAlign - 1U) /
                     kCombineVectorSlotSelectCountAlign) *
                    kCombineVectorSlotSelectCountAlign;

                SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
                DataCopyExtParams dst_copy_params {
                    1,
                    static_cast<uint32_t>(chunk_count * sizeof(int32_t)),
                    0,
                    0,
                    0};
                DataCopyPadExtParams<int32_t> dst_pad_params {
                    false, 0, 0, 0};
                DataCopyPad(
                    dstLocal,
                    dstGlobal[chunk_start],
                    dst_copy_params,
                    dst_pad_params);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                ShiftRight(
                    dstRankLocal,
                    dstLocal,
                    static_cast<int32_t>(slot_shift),
                    padded_count);
                CreateVecIndex(
                    routeIndices,
                    static_cast<int32_t>(chunk_start),
                    padded_count);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                Compares(
                    compareMask,
                    dstRankLocal,
                    static_cast<int32_t>(dest_rank),
                    CMPMODE::EQ,
                    padded_count);
                PipeBarrier<PIPE_V>();
                uint64_t selected_route_count = 0;
                GatherMask(
                    selectedRouteIndices,
                    routeIndices,
                    compareMask.ReinterpretCast<uint32_t>(),
                    true,
                    chunk_count,
                    {1U, 1U, 0U, 0U},
                    selected_route_count);
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                hidden_rows += selected_route_count;
                aclshmemx_submit_state_t submit_state{};
                aclshmemx_defer_t defer_action(submit_state);
                aclshmemx_submit_t submit_action(submit_state);
                for (uint64_t batch_start = 0;
                     batch_start < selected_route_count;
                     batch_start += kCombineUdmaWqeBatchSize) {
                    uint64_t batch_end = selected_route_count;
                    if (batch_end - batch_start > kCombineUdmaWqeBatchSize) {
                        batch_end = batch_start + kCombineUdmaWqeBatchSize;
                    }
                    // Defer the first N-1 requests without CQEs, then submit
                    // the final request as the batch's only CQE checkpoint.
                    for (uint64_t selected = batch_start;
                         selected + 1U < batch_end;
                         ++selected) {
                        const uint32_t route_idx = static_cast<uint32_t>(
                            selectedRouteIndices.GetValue(selected));
                        const int32_t dst_val =
                            dstLocal.GetValue(route_idx - chunk_start);
                        const uint32_t loff =
                            static_cast<uint32_t>(dst_val) & (NvS - 1U);
                        __gm__ HiddenT* remote_hidden =
                            published_hidden + static_cast<uint64_t>(loff) * H;
                        CombineUdmaGet(
                            gathered_hidden +
                                static_cast<uint64_t>(route_idx) * H,
                            remote_hidden,
                            wqe_staging,
                            H,
                            dest_rank,
                            qp_idx,
                            defer_action);
                    }

                    const uint64_t selected = batch_end - 1U;
                    const uint32_t route_idx = static_cast<uint32_t>(
                        selectedRouteIndices.GetValue(selected));
                    const int32_t dst_val =
                        dstLocal.GetValue(route_idx - chunk_start);
                    const uint32_t loff =
                        static_cast<uint32_t>(dst_val) & (NvS - 1U);
                    __gm__ HiddenT* remote_hidden =
                        published_hidden + static_cast<uint64_t>(loff) * H;
                    CombineUdmaGet(
                        gathered_hidden +
                            static_cast<uint64_t>(route_idx) * H,
                        remote_hidden,
                        wqe_staging,
                        H,
                        dest_rank,
                        qp_idx,
                        submit_action);
                }
            }
        } else {
            // Keep every aggregate batch on one QP. A submit state must never
            // span a chunk boundary where the 3:1 QP selection may change.
            for (uint32_t chunk_start = 0;
                 chunk_start < route_count;
                 chunk_start += kCombineSlotChunkCount) {
                uint32_t chunk_end = chunk_start + kCombineSlotChunkCount;
                if (chunk_end > route_count) {
                    chunk_end = route_count;
                }
                const uint32_t chunk_index =
                    chunk_start / kCombineSlotChunkCount;
                const uint32_t qp_idx =
                    CombineGetChunkQpIndex(chunk_index);
                aclshmemx_submit_state_t submit_state{};
                aclshmemx_defer_t defer_action(submit_state);
                aclshmemx_submit_t submit_action(submit_state);
                bool has_held_final = false;
                bool has_held_unsignaled = false;
                uint32_t held_final_route_idx = 0;
                uint32_t held_final_loff = 0;
                uint32_t held_unsignaled_route_idx = 0;
                uint32_t held_unsignaled_loff = 0;
                uint32_t deferred_in_batch = 0;
                // Refresh a complete route window through MTE2. Weighted mode
                // rewrites its normalized GM scratch every invocation; scalar
                // GM loads could otherwise reuse stale destination cache lines.
                CombineCopyGmToUbForScalar(
                    dstLocal, dst + chunk_start, chunk_end - chunk_start);
                for (uint32_t route_idx = chunk_start;
                     route_idx < chunk_end;
                     ++route_idx) {
                    const int32_t dst_val = dstLocal.GetValue(route_idx - chunk_start);
                    if (dst_val < 0 ||
                        CombineDecodeRank(dst_val, NvS) != dest_rank) {
                        continue;
                    }
                    ++hidden_rows;
                    const uint32_t loff = CombineDecodeLoff(dst_val, NvS);
                    if (!has_held_final) {
                        held_final_route_idx = route_idx;
                        held_final_loff = loff;
                        has_held_final = true;
                        continue;
                    }

                    if (has_held_unsignaled) {
                        __gm__ HiddenT* held_remote_hidden = published_hidden +
                            static_cast<uint64_t>(held_unsignaled_loff) * H;
                        CombineUdmaGet(
                            gathered_hidden + static_cast<uint64_t>(
                                held_unsignaled_route_idx) * H,
                            held_remote_hidden,
                            wqe_staging,
                            H,
                            dest_rank,
                            qp_idx,
                            defer_action);
                        ++deferred_in_batch;
                    }
                    held_unsignaled_route_idx = held_final_route_idx;
                    held_unsignaled_loff = held_final_loff;
                    has_held_unsignaled = true;
                    held_final_route_idx = route_idx;
                    held_final_loff = loff;

                    if (deferred_in_batch + 2U ==
                        kCombineUdmaWqeBatchSize) {
                        __gm__ HiddenT* held_remote_hidden = published_hidden +
                            static_cast<uint64_t>(held_unsignaled_loff) * H;
                        CombineUdmaGet(
                            gathered_hidden + static_cast<uint64_t>(
                                held_unsignaled_route_idx) * H,
                            held_remote_hidden,
                            wqe_staging,
                            H,
                            dest_rank,
                            qp_idx,
                            defer_action);
                        __gm__ HiddenT* final_remote_hidden = published_hidden +
                            static_cast<uint64_t>(held_final_loff) * H;
                        CombineUdmaGet(
                            gathered_hidden + static_cast<uint64_t>(
                                held_final_route_idx) * H,
                            final_remote_hidden,
                            wqe_staging,
                            H,
                            dest_rank,
                            qp_idx,
                            submit_action);
                        deferred_in_batch = 0;
                        has_held_final = false;
                        has_held_unsignaled = false;
                    }
                }
                if (has_held_unsignaled) {
                    __gm__ HiddenT* held_remote_hidden = published_hidden +
                        static_cast<uint64_t>(held_unsignaled_loff) * H;
                    CombineUdmaGet(
                        gathered_hidden + static_cast<uint64_t>(
                            held_unsignaled_route_idx) * H,
                        held_remote_hidden,
                        wqe_staging,
                        H,
                        dest_rank,
                        qp_idx,
                        defer_action);
                }
                if (has_held_final) {
                    __gm__ HiddenT* held_remote_hidden = published_hidden +
                        static_cast<uint64_t>(held_final_loff) * H;
                    CombineUdmaGet(
                        gathered_hidden + static_cast<uint64_t>(
                            held_final_route_idx) * H,
                        held_remote_hidden,
                        wqe_staging,
                        H,
                        dest_rank,
                        qp_idx,
                        submit_action);
                }
            }
        }
        }

        if (dest_rank != rank) {
            for (uint32_t qp_idx = 0;
                 qp_idx < kCombineUdmaQpNum;
                 ++qp_idx) {
                aclshmemx_udma_qp_quiet(
                    static_cast<int32_t>(dest_rank), qp_idx);
            }
        }

        CombinePublishGroupSignal(
            ub_base,
            sync_buffer,
            rank,
            dest_rank,
            group_rank_index,
            kCombineDoneSignalSlot,
            group_token);
        CombineWaitGroupSignal(
            sync_buffer,
            incoming_reader,
            rank,
            current_rank_index,
            kCombineDoneSignalSlot,
            group_token);
    }

    // The grant/done protocol has quieted every remote queue. All AIVs must
    // finish submitting before other AIVs reuse the staging area for reduction.
#if MOONEP_UDMA_PROFILE_STATISTIC
    const uint64_t submitted = AscendC::GetSystemCycle();
#endif
    CombineLocalAivBarrier();
#if MOONEP_UDMA_PROFILE_STATISTIC
    result.hidden_submit_cycles = submitted - hidden_submit_start_cycle;
    result.final_sync_cycles = AscendC::GetSystemCycle() - submitted;
#endif
    result.hidden_bytes =
        hidden_rows * static_cast<uint64_t>(H) * sizeof(HiddenT);
    return result;
}

#if MOONEP_UDMA_PROFILE_STATISTIC
__aicore__ inline void MoonEPUdmaCombinePrintHiddenBandwidth(
    GM_ADDR bandwidth_scratch,
    const CombineGatherResult& gather_result,
    uint64_t gather_cycles,
    uint32_t rank,
    uint32_t world_size,
    uint32_t core_idx,
    uint32_t core_num)
{
    if (bandwidth_scratch == nullptr) {
        return;
    }

    AscendC::GlobalTensor<int64_t> statsGlobal;
    statsGlobal.SetGlobalBuffer(
        reinterpret_cast<__gm__ int64_t*>(bandwidth_scratch));
    AscendC::GlobalTensor<int64_t> localStats =
        statsGlobal[core_idx * kCombineBandwidthStatsStride];
    localStats(kCombineStatHiddenBytes) =
        static_cast<int64_t>(gather_result.hidden_bytes);
    localStats(kCombineStatGatherCycles) =
        static_cast<int64_t>(gather_cycles);
    localStats(kCombineStatHiddenSubmitCycles) =
        static_cast<int64_t>(gather_result.hidden_submit_cycles);
    localStats(kCombineStatFinalSyncCycles) =
        static_cast<int64_t>(gather_result.final_sync_cycles);
    AscendC::PipeBarrier<PIPE_ALL>();
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<
        int64_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(localStats[0]);
    __asm__ __volatile__("");

    CombineLocalAivBarrier();
    if (core_idx == 0U) {
        uint64_t rank_hidden_bytes = 0;
        uint64_t max_gather_cycles = 0;
        uint64_t max_phase_cycles[2] = {};
        uint32_t max_phase_aiv[2] = {};
        for (uint32_t aiv_idx = 0; aiv_idx < core_num; ++aiv_idx) {
            AscendC::GlobalTensor<int64_t> coreStats =
                statsGlobal[aiv_idx * kCombineBandwidthStatsStride];
            __asm__ __volatile__("");
            AscendC::DataCacheCleanAndInvalid<
                int64_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(coreStats[0]);
            __asm__ __volatile__("");
            const uint64_t core_hidden_bytes =
                static_cast<uint64_t>(
                    coreStats.GetValue(kCombineStatHiddenBytes));
            const uint64_t core_gather_cycles =
                static_cast<uint64_t>(
                    coreStats.GetValue(kCombineStatGatherCycles));
            rank_hidden_bytes += core_hidden_bytes;
            if (core_gather_cycles > max_gather_cycles) {
                max_gather_cycles = core_gather_cycles;
            }
            for (uint32_t phase_idx = 0; phase_idx < 2U; ++phase_idx) {
                const uint64_t phase_cycles = static_cast<uint64_t>(
                    coreStats.GetValue(
                        phase_idx == 0 ? kCombineStatHiddenSubmitCycles : kCombineStatFinalSyncCycles));
                if (phase_cycles > max_phase_cycles[phase_idx]) {
                    max_phase_cycles[phase_idx] = phase_cycles;
                    max_phase_aiv[phase_idx] = aiv_idx;
                }
            }
        }

        const float gather_time_us =
            static_cast<float>(max_gather_cycles) /
            kCombineCyclesPerMicrosecond;
        const float hidden_bandwidth_gbps = gather_time_us > 0.0F
            ? static_cast<float>(rank_hidden_bytes) /
                gather_time_us / 1000.0F
            : 0.0F;
        AscendC::printf(
            "[moonep_combine_udma_weighted][dispatch-group-2qp-v1] rank=%u/%u "
            "GatherToStagingPhase hidden: "
            "data_bytes=%lld, time_us=%f, bandwidth=%f GB/s\n",
            rank,
            world_size,
            static_cast<long long>(rank_hidden_bytes),
            gather_time_us,
            hidden_bandwidth_gbps);

        AscendC::printf(
            "[moonep_combine_udma_weighted] rank=%u submit_and_quiet=%f us (aiv=%u), final_sync=%f us (aiv=%u)\n",
            rank, static_cast<float>(max_phase_cycles[0]) / kCombineCyclesPerMicrosecond, max_phase_aiv[0],
            static_cast<float>(max_phase_cycles[1]) / kCombineCyclesPerMicrosecond, max_phase_aiv[1]);
        AscendC::printf(
            "[moonep_combine_udma_weighted] rank=%u group_width=%u group_count=%u "
            "slowest_group_aiv=%u\n",
            rank,
            CombineGetGroupWidth(world_size),
            world_size / CombineGetGroupWidth(world_size),
            max_phase_aiv[0]);
    }
    // Keep other AIVs from reusing the buffer while AIV0 reads the reduction.
    CombineLocalAivBarrier();
}
#endif

// Queue selection operates on positive destinations. Decode the negative
// dedup markers in workspace so each original top-k weight is still applied.
__aicore__ inline void NormalizeWeightedDestinations(
    LocalTensor<uint8_t> ub_base, const __gm__ int32_t* source,
    __gm__ int32_t* normalized, uint32_t count, uint32_t core_idx) {
    uint32_t start_block = 0, end_block = 0;
    CombineSplitRange((count + 7U) / 8U, kCombineAivNum, core_idx,
                      start_block, end_block);
    const uint32_t start = start_block * 8U;
    const uint32_t end = end_block * 8U < count ? end_block * 8U : count;
    LocalTensor<int32_t> window = CombineMakeUbTensor<int32_t>(
        ub_base, 0, kCombineSlotChunkCount);
    for (uint32_t base = start; base < end; base += kCombineSlotChunkCount) {
        const uint32_t n = end - base < kCombineSlotChunkCount
            ? end - base : kCombineSlotChunkCount;
        CombineCopyGmToUbForScalar(window, source + base, n);
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t value = window.GetValue(i);
            window.SetValue(i, value < 0 ? ~value : value);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        CombineIssueUbToGm(normalized + base, window, n);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void moonep_udma_combine_weighted_kernel(
    GM_ADDR hidden_gm, GM_ADDR weights_gm, GM_ADDR dst_gm, GM_ADDR output_gm,
    GM_ADDR sync_buffer_gm, GM_ADDR workspace_gm, GM_ADDR bandwidth_scratch,
    GM_ADDR normalized_dst_gm, const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
    uint64_t invocation_magic) {
    uint32_t S = tiling.S;
    uint32_t H = tiling.H;
    uint32_t K = tiling.K;
    // Chunk geometry stays on NvS = S*K (dst decode); only the gather /
    // accumulate row bounds follow the real (pre-pad) token count.
    uint32_t NvS = S * K;
    uint32_t T = tiling.num_valid_tokens != 0 ? tiling.num_valid_tokens : S;
    uint32_t route_count = T * K;
    uint32_t rank = tiling.rank;

    uint32_t core_idx = get_block_idx();

    LocalTensor<uint8_t> ub_base;
    ub_base.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    ub_base.address_.bufferAddr = 0;
    ub_base.address_.dataLen = kCombineUbBytes;

    auto* published_hidden = reinterpret_cast<__gm__ bf16_t*>(hidden_gm);
    auto* dst_ptr = reinterpret_cast<__gm__ int32_t*>(normalized_dst_gm);
    auto* output_sh = reinterpret_cast<__gm__ bf16_t*>(output_gm);
    NormalizeWeightedDestinations(
        ub_base, reinterpret_cast<__gm__ int32_t*>(dst_gm), dst_ptr, route_count, core_idx);
    // All ranks must publish their expert outputs before submitting remote reads.
    aclshmemx_sync_vec_all();

#if MOONEP_UDMA_PROFILE_STATISTIC
    (void)GatherToStagingPhase<bf16_t>(
        ub_base, published_hidden, reinterpret_cast<__gm__ uint8_t*>(sync_buffer_gm),
        workspace_gm, dst_ptr, H, tiling.R, NvS, route_count, invocation_magic * 2U, rank, core_idx);
    const uint64_t gather_start_cycle = AscendC::GetSystemCycle();
#endif
    const auto gather_result = GatherToStagingPhase<bf16_t>(
        ub_base, published_hidden, reinterpret_cast<__gm__ uint8_t*>(sync_buffer_gm),
        workspace_gm, dst_ptr, H, tiling.R, NvS, route_count, invocation_magic * 2U + 1U, rank, core_idx);

#if MOONEP_UDMA_PROFILE_STATISTIC
    const uint64_t gather_end_cycle = AscendC::GetSystemCycle();
    MoonEPUdmaCombinePrintHiddenBandwidth(
        bandwidth_scratch,
        gather_result,
        gather_end_cycle - gather_start_cycle,
        rank,
        tiling.R,
        core_idx,
        kCombineAivNum);
#endif

    uint32_t begin = 0;
    uint32_t end = 0;
    CombineSplitRange(T, kCombineAivNum, core_idx, begin, end);
    if (begin < end) {
        ascend_moonep::combine::WeightedReduction<true> reduction(
            ub_base, kCombineUbBytes, published_hidden, reinterpret_cast<__gm__ bf16_t*>(workspace_gm),
            dst_ptr, reinterpret_cast<__gm__ float*>(weights_gm), output_sh, H, K, rank, tiling.R, NvS);
        reduction.Run(begin, end);
    }
}
