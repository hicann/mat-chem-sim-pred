/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../pde_common/pde_op_def.h"

namespace ops {

class FNOForward : public OpDef {
public:
    explicit FNOForward(const char* name) : OpDef(name) {
        ConfigureRequiredFloatNd(this->Input("input"));
        ConfigureRequiredFloatNd(this->Input("weights"));
        ConfigureRequiredFloatNd(this->Output("output"));

        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("grid_dim").AttrType(REQUIRED).Int();
        this->Attr("in_channels").AttrType(REQUIRED).Int();
        this->Attr("out_channels").AttrType(REQUIRED).Int();
        this->Attr("hidden_channels").AttrType(REQUIRED).Int();
        this->Attr("modes").AttrType(REQUIRED).Int();

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FNOForward);

}  // namespace ops
