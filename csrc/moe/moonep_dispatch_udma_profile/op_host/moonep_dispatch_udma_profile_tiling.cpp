// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_dispatch_udma_profile_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* list = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* data = context->GetTilingData<MoonepDispatchUdmaProfileTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (list == nullptr || list->GetSize() != 9 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = list->GetData();
    for (size_t i = 0; i < 8; ++i) {
        if (values[i] < 0 || values[i] > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
    }
    data->config.S = static_cast<uint32_t>(values[0]);
    data->config.H = static_cast<uint32_t>(values[1]);
    data->config.K = static_cast<uint32_t>(values[2]);
    data->config.R = static_cast<uint32_t>(values[3]);
    data->config.rank = static_cast<uint32_t>(values[4]);
    data->config.with_weights = static_cast<uint32_t>(values[5]);
    data->config.num_valid_tokens = static_cast<uint32_t>(values[6]);
    data->config.udma_dispatch_qp_count = static_cast<uint32_t>(values[7]);
    data->extra = static_cast<uint64_t>(values[8]);
    const auto blocks = ascend_moonep::kMoonEPAivNum;
    if (blocks == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepDispatchUdmaProfileCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepDispatchUdmaProfile).Tiling(Tile).TilingParse<MoonepDispatchUdmaProfileCompileInfo>(Parse);
}  // namespace optiling
