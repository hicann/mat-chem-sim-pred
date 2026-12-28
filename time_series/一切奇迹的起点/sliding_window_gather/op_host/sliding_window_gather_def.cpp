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

class SlidingWindowGather : public OpDef {
public:
    explicit SlidingWindowGather(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpDt{ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::vector<ge::DataType> i32Dt{ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::Format> ndF{ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("out").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("index").ParamType(REQUIRED).DataType(i32Dt).Format(ndF).UnknownShapeFormat(ndF);
        this->Attr("win").Int();
        this->Attr("stride").Int();
        this->Attr("dilation").Int();
#ifdef QIJI_SW_OPP_MODE
        this->SetInferShape(qiji_sw_opp::SwInferShape).SetInferDataType(qiji_sw_opp::SwInferDataType);
        this->AICore().SetTiling(qiji_sw_opp::SwTilingFunc);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(SlidingWindowGather);

}
