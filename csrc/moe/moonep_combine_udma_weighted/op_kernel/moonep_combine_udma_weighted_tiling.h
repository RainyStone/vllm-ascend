// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ascend_moonep/kernels/types.h"

struct MoonepCombineUdmaWeightedTiling {
    ascend_moonep::MoonEPUdmaCombineTilingData config;
    uint64_t extra;
};
