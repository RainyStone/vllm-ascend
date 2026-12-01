// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace ascend_moonep::mxfp8 {

constexpr uint32_t kGroup = 32;
constexpr uint32_t kMaxHidden = 16384;
constexpr uint32_t kBufferSlots = 2;
constexpr uint32_t kRowSlack = 128;
constexpr uint32_t kMaxPacketBytes = kMaxHidden + kMaxHidden / kGroup;

__aicore__ inline uint32_t PacketBytes(uint32_t hidden) {
    return hidden + hidden / kGroup;
}

__aicore__ inline uint32_t LogicalHidden(uint32_t packet_bytes) {
    return packet_bytes / (kGroup + 1) * kGroup;
}

__aicore__ inline void LoadPacket(
    AscendC::LocalTensor<uint8_t> staging,
    AscendC::GlobalTensor<uint8_t> activation,
    AscendC::GlobalTensor<uint8_t> scales,
    uint32_t hidden) {
    AscendC::DataCopy(staging, activation, hidden);
    AscendC::DataCopy(staging[hidden], scales, hidden / kGroup);
}

// The grouped-matmul tile may read one M block past the valid prefix.
__aicore__ inline uint32_t BoundedRows(uint32_t capacity, GM_ADDR rows_gm) {
    if (rows_gm == nullptr) {
        return capacity;
    }
    AscendC::GlobalTensor<int32_t> row_bound;
    row_bound.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rows_gm), 1);
    const int32_t bound = row_bound.GetValue(0);
    const uint32_t valid = bound > 0 ? static_cast<uint32_t>(bound) : 0U;
    return valid >= capacity || capacity - valid < kRowSlack ? capacity : valid + kRowSlack;
}

// The caller owns two packet-sized, 32-byte-aligned UB slots and events 0/1.
template<bool Pack>
__aicore__ inline void CopyRows(
    AscendC::LocalTensor<uint8_t> local,
    GM_ADDR activation, GM_ADDR scales, GM_ADDR wire,
    uint32_t rows, uint32_t hidden, uint32_t blocks) {
    using namespace AscendC;
    const uint32_t scale_bytes = hidden / kGroup;
    const uint32_t packet_bytes = PacketBytes(hidden);
    GlobalTensor<uint8_t> x, s, p;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(activation));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scales));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(wire));

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t slot = 0;
    for (uint32_t row = GetBlockIdx(); row < rows; row += blocks) {
        const TEventID event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
        auto staging = local[slot * packet_bytes];
        const uint64_t x_offset = static_cast<uint64_t>(row) * hidden;
        const uint64_t scale_offset = static_cast<uint64_t>(row) * scale_bytes;
        const uint64_t packet_offset = static_cast<uint64_t>(row) * packet_bytes;
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        if constexpr (Pack) {
            LoadPacket(staging, x[x_offset], s[scale_offset], hidden);
        } else {
            DataCopy(staging, p[packet_offset], packet_bytes);
        }
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        if constexpr (Pack) {
            DataCopy(p[packet_offset], staging, packet_bytes);
        } else {
            DataCopy(x[x_offset], staging, hidden);
            DataCopy(s[scale_offset], staging[hidden], scale_bytes);
        }
        SetFlag<HardEvent::MTE3_MTE2>(event);
        slot ^= 1U;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

}  // namespace ascend_moonep::mxfp8
