// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepPrefetch : public OpDef {
public:
    explicit MoonepPrefetch(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> weights{ge::DT_BF16};
        const std::initializer_list<ge::Format> ndFormats{ge::FORMAT_ND};
        this->Input("remote_expert").ParamType(REQUIRED).DataType(weights).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("experts_to_copy").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("prefetch_buffers").ParamType(REQUIRED).DataType(weights).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Attr("blocks").AttrType(REQUIRED).Int();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepPrefetch);
}  // namespace ops
