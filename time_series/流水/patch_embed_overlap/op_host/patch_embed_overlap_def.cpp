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

class PatchEmbedOverlap : public OpDef
{
public:
    explicit PatchEmbedOverlap(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("pad_mask").ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Attr("patch_len").AttrType(REQUIRED).Int();
        this->Attr("stride").AttrType(REQUIRED).Int();
        this->Attr("pad_mode").AttrType(REQUIRED).Int();
#ifdef PATCH_EMBED_OVERLAP_OPP
        this->SetInferShape(ge::InferPatchEmbedOverlapShape)
            .SetInferDataType(ge::InferPatchEmbedOverlapDataType);
        this->AICore().SetTiling(optiling::TilePatchEmbedOverlap);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(PatchEmbedOverlap);

}  // namespace ops
