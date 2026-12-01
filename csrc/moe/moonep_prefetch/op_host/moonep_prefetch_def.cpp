// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepPrefetch : public OpDef {
public:
    explicit MoonepPrefetch(const char* name) : OpDef(name)
    {
        this->Input("remote_expert").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("experts_to_copy").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("prefetch_buffers").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("blocks").AttrType(REQUIRED).Int();
        this->Attr("prefetch_qp").AttrType(REQUIRED).Int();
        this->Attr("use_udma").AttrType(REQUIRED).Bool();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepPrefetch);
}  // namespace ops
