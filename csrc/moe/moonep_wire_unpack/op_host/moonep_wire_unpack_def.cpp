// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepWireUnpack : public OpDef {
public:
    explicit MoonepWireUnpack(const char* name) : OpDef(name)
    {
        this->Input("wire").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("row_bound").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("activation").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("scale").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("hidden").AttrType(REQUIRED).Int();
        this->Attr("blocks").AttrType(REQUIRED).Int();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepWireUnpack);
}  // namespace ops
