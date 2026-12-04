// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "shmem.h"

namespace ascend_moonep::combine {
using namespace AscendC;

// Staged remote rows come from UDMA workspace in source-route order. Direct
// gathers issue MTE reads against the destination rank's symmetric BF16 shard.
template <bool RemoteRowsStaged>
class WeightedReduction {
public:
    __aicore__ WeightedReduction(LocalTensor<uint8_t> ub, uint32_t ub_bytes,
        __gm__ bfloat16_t* published, __gm__ bfloat16_t* staged,
        __gm__ int32_t* destinations, __gm__ float* coefficients,
        __gm__ bfloat16_t* output, uint32_t hidden, uint32_t topk,
        uint32_t rank, uint32_t world_size, uint32_t shard_rows)
        : ub_(ub), published_(published), staged_(staged), hidden_(hidden), topk_(topk),
          rank_(rank), world_size_(world_size), shard_rows_(shard_rows) {
        dst_.SetGlobalBuffer(destinations);
        weights_.SetGlobalBuffer(coefficients);
        output_.SetGlobalBuffer(output);
        weight_stride_ = (topk + 7U) / 8U * 8U;
        row_bytes_ = hidden * sizeof(bfloat16_t);
        // Two FP32 arithmetic rows and two BF16 output rows precede the banks.
        const uint32_t fixed = kMetadataBytes + 6U * row_bytes_;
        if (hidden > 0U && hidden % 16U == 0U && topk > 0U && topk <= kMaxK && fixed < ub_bytes) {
            rows_per_bank_ = (ub_bytes - fixed) / (2U * row_bytes_);
            if (rows_per_bank_ > kMaxBankRows) {
                rows_per_bank_ = kMaxBankRows;
            }
        }
    }

    __aicore__ void Run(uint32_t begin, uint32_t end) {
        if (rows_per_bank_ == 0) {
            return;
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        for (uint32_t token = begin; token < end; token += kWindowTokens) {
            const uint32_t count = end - token < kWindowTokens ? end - token : kWindowTokens;
            LoadMetadata(token, count);
            const uint32_t routes = count * topk_;
            // A bank contains consecutive routes, potentially spanning tokens.
            // Keep both banks in flight and accumulate in original top-k order.
            uint32_t masks[2] = {};
            masks[0] = IssueBank(0, token, 0, routes);
            if (rows_per_bank_ < routes) {
                masks[1] = IssueBank(1, token, rows_per_bank_, routes);
            }
            uint32_t bank = 0;
            uint32_t k = 0;
            uint32_t result = token;
            bool have_value = false;
            for (uint32_t first = 0; first < routes; first += rows_per_bank_) {
                const auto event = bank == 0 ? EVENT_ID0 : EVENT_ID1;
                WaitFlag<HardEvent::MTE2_V>(event);
                for (uint32_t i = 0; i < rows_per_bank_ && first + i < routes; ++i) {
                    if (masks[bank] & (1U << i)) {
                        const float coefficient = Weights().GetValue((result - token) * weight_stride_ + k);
                        auto acc = Acc();
                        auto term = have_value ? Tmp() : acc;
                        Cast(term, Row(bank, i), RoundMode::CAST_NONE, hidden_);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::S_V>(EVENT_ID4);
                        WaitFlag<HardEvent::S_V>(EVENT_ID4);
                        Muls(term, term, coefficient, hidden_);
                        PipeBarrier<PIPE_V>();
                        if (have_value) {
                            Add(acc, acc, term, hidden_);
                            PipeBarrier<PIPE_V>();
                        }
                        have_value = true;
                    }
                    if (++k == topk_) {
                        Store(result++, have_value);
                        have_value = false;
                        k = 0;
                    }
                }
                const uint32_t next = first + 2U * rows_per_bank_;
                if (next < routes) {
                    SetFlag<HardEvent::V_MTE2>(event);
                    WaitFlag<HardEvent::V_MTE2>(event);
                    masks[bank] = IssueBank(bank, token, next, routes);
                }
                bank ^= 1U;
            }
            // The two banks and the scalar metadata are reused in the next window.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

private:
    static constexpr uint32_t kWindowTokens = 16;
    static constexpr uint32_t kMaxK = 16;
    // Direct reads share remote links; a shallow queue avoids peer bursts.
    // Staged UDMA rows are local and benefit from a deeper read queue.
    static constexpr uint32_t kMaxBankRows = RemoteRowsStaged ? 8 : 2;
    static constexpr uint32_t kMetadataBytes = kWindowTokens * kMaxK * (sizeof(int32_t) + sizeof(float));

    __aicore__ LocalTensor<int32_t> Dst() { return ub_.template ReinterpretCast<int32_t>(); }
    __aicore__ LocalTensor<float> Weights() { return ub_[kMetadataBytes / 2].template ReinterpretCast<float>(); }
    __aicore__ LocalTensor<float> Acc() { return ub_[kMetadataBytes].template ReinterpretCast<float>(); }
    __aicore__ LocalTensor<float> Tmp() { return ub_[kMetadataBytes + 2 * row_bytes_].template ReinterpretCast<float>(); }
    __aicore__ LocalTensor<bfloat16_t> Row(uint32_t bank, uint32_t i) {
        return ub_[kMetadataBytes + (6 + rows_per_bank_ * bank + i) * row_bytes_].template ReinterpretCast<bfloat16_t>();
    }

    __aicore__ void LoadMetadata(uint32_t token, uint32_t count) {
        DataCopyExtParams params{1, count * topk_ * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(Dst(), dst_[token * topk_], params, DataCopyPadExtParams<int32_t>{});
        DataCopy(Weights(), weights_[static_cast<uint64_t>(token) * weight_stride_], count * weight_stride_);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ uint32_t IssueBank(uint32_t bank, uint32_t token, uint32_t first, uint32_t routes) {
        uint32_t mask = 0;
        const auto event = bank == 0 ? EVENT_ID0 : EVENT_ID1;
        for (uint32_t i = 0; i < rows_per_bank_ && first + i < routes; ++i) {
            const int32_t encoded = Dst().GetValue(first + i);
            const uint32_t dst = encoded < 0 ? ~static_cast<uint32_t>(encoded) : static_cast<uint32_t>(encoded);
            const uint32_t peer = dst / shard_rows_;
            if (peer >= world_size_) {
                continue;
            }
            const uint32_t offset = dst - peer * shard_rows_;
            LoadRow(Row(bank, i), peer, offset, token * topk_ + first + i, event);
            mask |= 1U << i;
        }
        SetFlag<HardEvent::MTE2_V>(event);
        return mask;
    }

    __aicore__ void LoadRow(LocalTensor<bfloat16_t> row, uint32_t peer, uint32_t offset,
                            uint32_t route, TEventID event) {
        auto* source = published_ + static_cast<uint64_t>(offset) * hidden_;
        if (peer != rank_) {
            if constexpr (RemoteRowsStaged) {
                source = staged_ + static_cast<uint64_t>(route) * hidden_;
            } else {
                auto* target = reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr());
                aclshmemx_mte_get_nbi(target, source, hidden_, peer, event);
                return;
            }
        }
        GlobalTensor<bfloat16_t> local;
        local.SetGlobalBuffer(source, hidden_);
        DataCopy(row, local, hidden_);
    }

    __aicore__ void Store(uint32_t token, bool have_value) {
        auto acc = Acc();
        if (!have_value) {
            Duplicate(acc, 0.0f, hidden_);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t bank = token & 1U;
        const auto event = bank == 0 ? EVENT_ID2 : EVENT_ID3;
        auto row = ub_[kMetadataBytes + (4 + bank) * row_bytes_].template ReinterpretCast<bfloat16_t>();
        WaitFlag<HardEvent::MTE3_V>(event);
        Cast(row, acc, RoundMode::CAST_RINT, hidden_);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output_[static_cast<uint64_t>(token) * hidden_], row, hidden_);
        SetFlag<HardEvent::MTE3_V>(event);
    }

    LocalTensor<uint8_t> ub_;
    GlobalTensor<int32_t> dst_;
    GlobalTensor<float> weights_;
    GlobalTensor<bfloat16_t> output_;
    __gm__ bfloat16_t* published_;
    __gm__ bfloat16_t* staged_;
    uint32_t hidden_;
    uint32_t topk_;
    uint32_t rank_;
    uint32_t world_size_;
    uint32_t shard_rows_;
    uint32_t weight_stride_;
    uint32_t row_bytes_;
    uint32_t rows_per_bank_ = 0;
};

}  // namespace ascend_moonep::combine
