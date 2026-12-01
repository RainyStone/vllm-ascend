#pragma once

// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Byte-exact MXFP8 activation/scale framing. No floating-point arithmetic.
#include <cstdint>
#include "mxfp8_wire_kernels.h"
#include "moonep_wire_tiling.h"
using namespace AscendC;
namespace {
using ascend_moonep::mxfp8::kMaxHidden;

template<bool Pack>
__aicore__ inline void RunMxfp8Wire(
    GM_ADDR activation, GM_ADDR scale, GM_ADDR wire, const MoonepWireTiling& args, GM_ADDR rows_gm = nullptr) {
    using namespace ascend_moonep::mxfp8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kBufferSlots * PacketBytes(args.hidden));
    CopyRows<Pack>(storage.Get<uint8_t>(), activation, scale, wire,
                  BoundedRows(args.rows, rows_gm), args.hidden, args.blocks);
}
}  // namespace
