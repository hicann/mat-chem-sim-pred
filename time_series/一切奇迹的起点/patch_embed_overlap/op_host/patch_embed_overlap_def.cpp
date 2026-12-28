/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_DEF_H
#define QIJI_PE_DEF_H

#include <vector>
#include "register/op_def_registry.h"

namespace ops {

class PatchEmbedOverlap : public OpDef {
public:
    explicit PatchEmbedOverlap(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpDt{ge::DT_FLOAT};
        const std::vector<ge::DataType> i8Dt{ge::DT_INT8};
        const std::vector<ge::Format> ndF{ge::FORMAT_ND};
        this->Input("x").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("z").ParamType(REQUIRED).DataType(fpDt).Format(ndF).UnknownShapeFormat(ndF);
        this->Output("pad_mask").ParamType(REQUIRED).DataType(i8Dt).Format(ndF).UnknownShapeFormat(ndF);
        this->Attr("patch_len").AttrType(REQUIRED).Int();
        this->Attr("stride").AttrType(REQUIRED).Int();
        this->Attr("pad").AttrType(REQUIRED).String();
#ifdef QIJI_PE_OPP_MODE
        this->SetInferShape(qiji_pe_opp::InferShapePatchEmbedOverlap)
            .SetInferDataType(qiji_pe_opp::InferDataTypePatchEmbedOverlap);
        this->AICore().SetTiling(qiji_pe_opp::TilingPatchEmbedOverlap);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(PatchEmbedOverlap);

}

#endif
