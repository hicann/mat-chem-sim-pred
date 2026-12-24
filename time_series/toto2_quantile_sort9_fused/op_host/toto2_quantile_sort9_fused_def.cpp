/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops {

class Toto2QuantileSort9Fused : public OpDef {
public:
    explicit Toto2QuantileSort9Fused(const char* name) : OpDef(name)
    {
        this->Input("input").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("groups").AttrType(REQUIRED).Int();
#ifdef TOTO2_SORT9_OPP
        this->SetInferShape(timeseries_host::CopyFirstInputShape).SetInferDataType(timeseries_host::CopyFirstInputDataType);
        this->AICore().SetTiling(optiling::TileSort9);
        this->AICore().AddConfig("ascend910b");
#else
        this->AICore().AddConfig("ascend950pr_9579");
#endif
    }
};

OP_ADD(Toto2QuantileSort9Fused);

}  // namespace ops
