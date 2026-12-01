// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepCombineWeighted : public OpDef {
public:
    explicit MoonepCombineWeighted(const char* name) : OpDef(name)
    {
        this->Input("hidden_buf").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("source_topk_weights_sk").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dst").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dup_groups").ParamType(OPTIONAL)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dup_loffs").ParamType(OPTIONAL)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dup_counts").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("hidden_sk_out").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("launch_config").AttrType(REQUIRED).ListInt();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepCombineWeighted);
}  // namespace ops
