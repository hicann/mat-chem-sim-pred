/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops
{

class Fft3dBatchComplex : public OpDef
{
public:
    explicit Fft3dBatchComplex(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("inverse").AttrType(REQUIRED).Bool();
        this->Attr("norm_mode").AttrType(REQUIRED).Int();
        this->Attr("axes_mask").AttrType(REQUIRED).Int();
#ifdef FFT3D_BATCH_COMPLEX_OPP
        this->SetInferShape(ge::InferFft3dBatchComplexShape).SetInferDataType(ge::InferFft3dBatchComplexDataType);
        this->AICore().SetTiling(optiling::TileFft3dBatchComplex);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Fft3dBatchComplex);

}  // namespace ops
