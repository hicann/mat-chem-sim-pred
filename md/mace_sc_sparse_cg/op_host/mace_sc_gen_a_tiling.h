/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_SC_GEN_A_TILING_H_
#define MACE_SC_GEN_A_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling
{
BEGIN_TILING_DATA_DEF(MaceScGenATilingData)
TILING_DATA_FIELD_DEF(uint32_t, blockNum);
TILING_DATA_FIELD_DEF(uint32_t, node0);
TILING_DATA_FIELD_DEF(uint32_t, validNodes);
TILING_DATA_FIELD_DEF(uint32_t, mc);
TILING_DATA_FIELD_DEF(uint32_t, pad0);
TILING_DATA_FIELD_DEF(uint32_t, pad1);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MaceScGenA, MaceScGenATilingData)
}  // namespace optiling
#endif
