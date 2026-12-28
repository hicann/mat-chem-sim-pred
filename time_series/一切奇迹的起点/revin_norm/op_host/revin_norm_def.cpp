/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "register/op_def_registry.h"

namespace ops {

class RevinNorm : public OpDef {
public:
    explicit RevinNorm(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpDt{ge::DT_FLOAT};
        const std::vector<ge::Format> ndF{ge::FORMAT_ND};
        for (const char* inPort : {"x", "gamma", "beta"}) {
            this->Input(inPort).ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        }
        for (const char* outPort : {"y", "mean", "std_out"}) {
            this->Output(outPort).ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        }
        this->Attr("eps").AttrType(REQUIRED).Float();
        this->Attr("affine").AttrType(REQUIRED).Bool();
#ifdef QIJI_RN_OPP_MODE
        this->SetInferShape(ge::RnInferShape).SetInferDataType(ge::RnInferDataType);
        this->AICore().SetTiling(optiling::RnTilingFunc);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(RevinNorm);

}
