// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "../../moonep_home_gmm_bf16/op_kernel/home_gmm_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* config = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* data = context->GetTilingData<MoonepHomeGmmBf16Tiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (config == nullptr || config->GetSize() != 6 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = config->GetData();
    if (values[0] <= 0 || values[1] <= 0 || values[0] % 16 != 0 || values[1] % 16 != 0 ||
        values[2] <= 0 || values[3] < 0 || values[4] <= values[3] || values[4] > values[2] ||
        values[5] <= 0 || values[2] > std::numeric_limits<uint32_t>::max() ||
        values[5] > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const RangeArgs range{static_cast<uint64_t>(values[0]), static_cast<uint64_t>(values[1]),
        static_cast<uint32_t>(values[2]), static_cast<uint32_t>(values[3]),
        static_cast<uint32_t>(values[4]), static_cast<uint32_t>(values[5])};
    const auto* transposed = attrs->GetAttrPointer<bool>(1);
    const auto* nz = attrs->GetAttrPointer<bool>(2);
    if (transposed == nullptr || nz == nullptr) {
        return ge::GRAPH_FAILED;
    }
    matmul_tiling::MatmulApiTiling tiler;
    using namespace matmul_tiling;
    tiler.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16, false);
    tiler.SetBType(TPosition::GM, *nz ? CubeFormat::NZ : CubeFormat::ND, DataType::DT_BF16, *transposed);
    tiler.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16);
    tiler.SetBias(false);
    constexpr int64_t kTileM = 128;
    constexpr int64_t kTileN = 128;
    tiler.SetOrgShape(kTileM, range.n, range.k);
    tiler.SetShape(kTileM, kTileN, range.k);
    tiler.SetFixSplit(kTileM, kTileN, -1);
    Bf16Plan plan{};
    if (tiler.GetTiling(plan.tiling) < 0) {
        return ge::GRAPH_FAILED;
    }
    plan.k = range.k;
    plan.n = range.n;
    plan.cores = range.cores;
    plan.transposed = *transposed;
    plan.nz = *nz;
    *data = {range, plan};
    context->SetBlockDim(range.cores);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace
struct MoonepHomeGmmBf16CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepHomeGmmBf16).Tiling(Tile).TilingParse<MoonepHomeGmmBf16CompileInfo>(Parse);
}  // namespace optiling
