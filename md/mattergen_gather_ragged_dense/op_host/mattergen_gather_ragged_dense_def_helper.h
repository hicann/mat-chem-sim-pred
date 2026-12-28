/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GATHER_RAGGED_DENSE_DEF_HELPER_H_
#define MATTERGEN_GATHER_RAGGED_DENSE_DEF_HELPER_H_

#include "register/op_def_registry.h"

namespace mattergen_grd_def_detail
{

inline void AddInput(ops::OpDef& def, const char* name, ge::DataType dtype)
{
    def.Input(name).ParamType(ops::REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
}

inline void AddOutput(ops::OpDef& def, const char* name, ge::DataType dtype)
{
    def.Output(name).ParamType(ops::REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
}

inline void AddRequiredIntAttr(ops::OpDef& def, const char* name) { def.Attr(name).AttrType(ops::REQUIRED).Int(); }

inline void AddAscendConfigs(ops::OpDef& def)
{
    def.AICore().AddConfig("ascend910b");
    def.AICore().AddConfig("ascend910_93");
    def.AICore().AddConfig("ascend910c");
}

}  // namespace mattergen_grd_def_detail

#endif  // MATTERGEN_GATHER_RAGGED_DENSE_DEF_HELPER_H_
