// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct RangeArgs {
    uint64_t k;
    uint64_t n;
    uint32_t groups;
    uint32_t begin;
    uint32_t end;
    uint32_t cores;
};

struct Bf16Plan {
    TCubeTiling tiling;
    uint64_t k;
    uint64_t n;
    uint32_t cores;
    uint32_t transposed;
    uint32_t nz;
};

struct MoonepHomeGmmBf16Tiling {
    RangeArgs range;
    Bf16Plan plan;
};
