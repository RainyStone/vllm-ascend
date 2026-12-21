#pragma once

// Ascend950 UDMA weighted Combine gathers BF16 expert outputs via two QPs.
// The kernel stages remote rows in local memory,
// and applies source-rank FP32 route weights before writing BF16 token outputs.

#include "kernel_operator.h"
#include "ascend_moonep/kernels/types.h"
#include "shmem.h"
#include "moonep_combine_reduce.h"

using namespace AscendC;

using bf16_t = bfloat16_t;

static constexpr uint32_t kCombineAivNum =
    ascend_moonep::kMoonEPAivNum;
static constexpr uint32_t kCombineUdmaQpNum =
    ascend_moonep::kMoonEPUdmaCombineQpCount;
static_assert(kCombineUdmaQpNum == 2,
              "MoonEP weighted UDMA GET assignment requires exactly two QPs");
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

// Match the 6:2 port split used by dispatch. For every four chunks, send
// three through QP0 and one through QP1. One AIV owns both QPs per remote PE.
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

__forceinline__ __aicore__ void CombineLocalAivBarrier() {
    // SHMEM's internal core barrier selects hardware SyncAll for MIX builds
    // and its soft AIV barrier otherwise.  Unlike barrier_all_vec this never
    // waits for a peer rank.
    aclshmemi_sync_core<true>();
}

__forceinline__ __aicore__ bool CombineGetSlotShift(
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
__aicore__ void GatherToStagingPhase(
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

    CombineLocalAivBarrier();

    uint32_t slot_shift = 0;
    const bool power_of_two =
        CombineGetSlotShift(NvS, slot_shift);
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
            const int32_t peer_start = static_cast<int32_t>(dest_rank * NvS);
            const int32_t peer_last = static_cast<int32_t>((dest_rank + 1U) * NvS - 1U);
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

                // Destinations belonging to this peer occupy one closed
                // interval. Reuse rank scratch for the upper-bound mask when
                // the per-peer shard size cannot be decoded with a shift.
                auto upper_mask = dstRankLocal.ReinterpretCast<uint8_t>();
                if (power_of_two) {
                    ShiftRight(dstRankLocal, dstLocal, static_cast<int32_t>(slot_shift), padded_count);
                } else {
                    Compares(compareMask, dstLocal, peer_start, CMPMODE::GE, padded_count);
                    Compares(upper_mask, dstLocal, peer_last, CMPMODE::LE, padded_count);
                }
                CreateVecIndex(routeIndices, static_cast<int32_t>(chunk_start), padded_count);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                if (power_of_two) {
                    Compares(compareMask, dstRankLocal, static_cast<int32_t>(dest_rank), CMPMODE::EQ, padded_count);
                } else {
                    auto selected_bits = compareMask.ReinterpretCast<uint16_t>();
                    And(selected_bits, selected_bits, upper_mask.ReinterpretCast<uint16_t>(), padded_count / 16U);
                }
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
                            static_cast<uint32_t>(dst_val - peer_start);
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
                        static_cast<uint32_t>(dst_val - peer_start);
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
    CombineLocalAivBarrier();
}

__aicore__ inline void moonep_udma_combine_weighted_kernel(
    GM_ADDR hidden_gm, GM_ADDR weights_gm, GM_ADDR dst_gm, GM_ADDR output_gm,
    GM_ADDR sync_buffer_gm, GM_ADDR workspace_gm,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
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
    auto* dst_ptr = reinterpret_cast<__gm__ int32_t*>(dst_gm);
    auto* output_sh = reinterpret_cast<__gm__ bf16_t*>(output_gm);
    // All ranks must publish their expert outputs before submitting remote reads.
    aclshmemx_sync_vec_all();

    GatherToStagingPhase<bf16_t>(
        ub_base, published_hidden, reinterpret_cast<__gm__ uint8_t*>(sync_buffer_gm),
        workspace_gm, dst_ptr, H, tiling.R, NvS, route_count, invocation_magic * 2U + 1U, rank, core_idx);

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
