// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_combine_weighted_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* list = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* data = context->GetTilingData<MoonepCombineWeightedTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (list == nullptr || list->GetSize() != 9 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = list->GetData();
    for (size_t i = 0; i < 9; ++i) {
        if (values[i] < 0 || values[i] > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
    }
    data->config.rank = static_cast<uint32_t>(values[0]);
    data->config.world_size = static_cast<uint32_t>(values[1]);
    data->config.num_tokens = static_cast<uint32_t>(values[2]);
    data->config.hidden = static_cast<uint32_t>(values[3]);
    data->config.num_topk = static_cast<uint32_t>(values[4]);
    data->config.block_dim = static_cast<uint32_t>(values[5]);
    data->config.with_weight = static_cast<uint32_t>(values[6]);
    data->config.reserved = static_cast<uint32_t>(values[7]);
    data->config.num_valid_tokens = static_cast<uint32_t>(values[8]);
    const auto blocks = ascend_moonep::kMoonEPAivNum;
    if (blocks == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepCombineWeightedCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepCombineWeighted).Tiling(Tile).TilingParse<MoonepCombineWeightedCompileInfo>(Parse);
}  // namespace optiling
