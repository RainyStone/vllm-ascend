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
    auto* data = context->GetTilingData<RangeArgs>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (config == nullptr || config->GetSize() != 6 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = config->GetData();
    if (values[0] <= 0 || values[1] <= 0 || values[0] % 128 != 0 || values[1] % 128 != 0 ||
        values[2] <= 0 || values[3] < 0 || values[4] <= values[3] || values[4] > values[2] ||
        values[5] <= 0 || values[2] > std::numeric_limits<uint32_t>::max() ||
        values[5] > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const RangeArgs range{static_cast<uint64_t>(values[0]), static_cast<uint64_t>(values[1]),
        static_cast<uint32_t>(values[2]), static_cast<uint32_t>(values[3]),
        static_cast<uint32_t>(values[4]), static_cast<uint32_t>(values[5])};
    *data = range;
    context->SetBlockDim(range.cores);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace
struct MoonepHomeGmmMxfp4CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepHomeGmmMxfp4).Tiling(Tile).TilingParse<MoonepHomeGmmMxfp4CompileInfo>(Parse);
}  // namespace optiling
