/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_HOST_TILING_H_
#define MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_HOST_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling
{
BEGIN_TILING_DATA_DEF(MattergenSortedCsrTripletEnumerateTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numQueries);
TILING_DATA_FIELD_DEF(uint32_t, numValues);
TILING_DATA_FIELD_DEF(uint32_t, numRows);
TILING_DATA_FIELD_DEF(uint32_t, tripletCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenSortedCsrTripletEnumerate, MattergenSortedCsrTripletEnumerateTilingData)

BEGIN_TILING_DATA_DEF(MattergenSortedCsrTripletEnumeratePrepTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numQueries);
TILING_DATA_FIELD_DEF(uint32_t, numValues);
TILING_DATA_FIELD_DEF(uint32_t, numRows);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenSortedCsrTripletEnumeratePrep, MattergenSortedCsrTripletEnumeratePrepTilingData)
BEGIN_TILING_DATA_DEF(MattergenSortedCsrTripletEnumerateWriteTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numQueries);
TILING_DATA_FIELD_DEF(uint32_t, tripletCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenSortedCsrTripletEnumerateWrite, MattergenSortedCsrTripletEnumerateWriteTilingData)
}  // namespace optiling
#endif  // MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_HOST_TILING_H_
