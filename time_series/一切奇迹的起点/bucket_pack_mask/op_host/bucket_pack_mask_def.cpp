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

class BucketPackMask : public OpDef {
public:
    explicit BucketPackMask(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpDt{ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::vector<ge::DataType> i32Dt{ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::DataType> i8Dt{ge::DT_INT8, ge::DT_INT8};
        const std::vector<ge::Format> ndF{ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("seqs").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Input("offsets").ParamType(REQUIRED).DataType(i32Dt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("packed").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("mask").ParamType(REQUIRED).DataType(i8Dt).Format(ndF).UnknownShapeFormat(ndF);
        for (const char* metaOut : {"inverse", "caps"}) {
            this->Output(metaOut).ParamType(REQUIRED).DataType(i32Dt).Format(ndF).UnknownShapeFormat(ndF);
        }
        this->Attr("boundaries").AttrType(REQUIRED).ListInt();
        this->Attr("pad_value").AttrType(REQUIRED).Float(0.0f);
#ifdef QIJI_BP_OPP_MODE
        this->SetInferShape(qiji_bp_opp::InferShapeBucketPackMask)
            .SetInferDataType(qiji_bp_opp::InferDataTypeBucketPackMask);
        this->AICore().SetTiling(qiji_bp_opp::TilingBucketPackMask);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(BucketPackMask);

}
