/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_TILING_H_
#define MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(MattergenReorderSymmetricEdgesTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, numImages);
TILING_DATA_FIELD_DEF(uint32_t, edgeCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenReorderSymmetricEdges, MattergenReorderSymmetricEdgesTilingData)

BEGIN_TILING_DATA_DEF(MattergenReorderSymmetricEdgesPrepTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, numImages);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenReorderSymmetricEdgesPrep, MattergenReorderSymmetricEdgesPrepTilingData)

BEGIN_TILING_DATA_DEF(MattergenReorderSymmetricEdgesWriteTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, edgeCapacity);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MattergenReorderSymmetricEdgesWrite, MattergenReorderSymmetricEdgesWriteTilingData)
}  // namespace optiling

#endif  // MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_TILING_H_
