/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_PBC_RADIUS_NL_TILING_FIELDS_H_
#define MACE_PBC_RADIUS_NL_TILING_FIELDS_H_

#define MACE_PBC_NL_COMMON_TILING_FIELDS            \
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);      \
    TILING_DATA_FIELD_DEF(uint32_t, nTotal);        \
    TILING_DATA_FIELD_DEF(uint32_t, numGraphs);     \
    TILING_DATA_FIELD_DEF(uint32_t, hasPtr);        \
    TILING_DATA_FIELD_DEF(uint32_t, eMax);          \
    TILING_DATA_FIELD_DEF(uint32_t, maskStrideRow); \
    TILING_DATA_FIELD_DEF(uint32_t, numShifts);     \
    TILING_DATA_FIELD_DEF(uint32_t, tileJ);         \
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerBatch);  \
    TILING_DATA_FIELD_DEF(float, cutoffSq)

#endif  // MACE_PBC_RADIUS_NL_TILING_FIELDS_H_
