// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include "register/op_impl_registry.h"
#include "../../moonep_wire_pack/op_kernel/moonep_wire_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    auto* data = context->GetTilingData<MoonepWireTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (attrs == nullptr || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* rows = attrs->GetAttrPointer<int64_t>(0);
    const auto* hidden = attrs->GetAttrPointer<int64_t>(1);
    const auto* blocks = attrs->GetAttrPointer<int64_t>(2);
    if (rows == nullptr || *rows <= 0 || *rows > std::numeric_limits<uint32_t>::max() ||
        hidden == nullptr || *hidden <= 0 || *hidden > 16384 || *hidden % 1024 != 0 ||
        blocks == nullptr || *blocks <= 0 || *blocks > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    *data = {static_cast<uint32_t>(*rows), static_cast<uint32_t>(*hidden), static_cast<uint32_t>(*blocks)};
    context->SetBlockDim(data->blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace
struct MoonepWireUnpackCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepWireUnpack).Tiling(Tile).TilingParse<MoonepWireUnpackCompileInfo>(Parse);
}  // namespace optiling
