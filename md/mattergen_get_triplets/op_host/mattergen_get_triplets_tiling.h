/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GET_TRIPLETS_HOST_TILING_H_
#define MATTERGEN_GET_TRIPLETS_HOST_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling
{
BEGIN_TILING_DATA_DEF(MattergenGetTripletsTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, numAtoms);
TILING_DATA_FIELD_DEF(uint32_t, tripletCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenGetTriplets, MattergenGetTripletsTilingData)

BEGIN_TILING_DATA_DEF(MattergenGetTripletsPrepTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, numAtoms);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenGetTripletsPrep, MattergenGetTripletsPrepTilingData)
BEGIN_TILING_DATA_DEF(MattergenGetTripletsWriteTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, tripletCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenGetTripletsWrite, MattergenGetTripletsWriteTilingData)
}  // namespace optiling
#endif  // MATTERGEN_GET_TRIPLETS_HOST_TILING_H_
