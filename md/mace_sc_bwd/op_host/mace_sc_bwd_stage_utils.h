/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SC_BWD_STAGE_UTILS_H_
#define MACE_SC_BWD_STAGE_UTILS_H_

#include <cstddef>
#include <cstdint>

#include "../../common/mace_off_host_utils.h"

namespace mace_sc_bwd_host
{

inline bool HasInputShapes(gert::TilingContext* context, size_t count)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < count; ++i)
    {
        if (context->GetInputShape(i) == nullptr) return false;
    }
    return true;
}

inline bool IsMatrixWithRows(const gert::Shape& shape, int64_t rows)
{
    return shape.GetDimNum() == 2U && shape.GetDim(0) == rows;
}

inline bool IsMatrixWithWidth(const gert::Shape& shape, int64_t width)
{
    return shape.GetDimNum() == 2U && shape.GetDim(1) == width;
}

inline bool IsVector(const gert::Shape& shape) { return shape.GetDimNum() == 1U; }

inline bool IsVectorOfSize(const gert::Shape& shape, int64_t size)
{
    return IsVector(shape) && shape.GetDim(0) == size;
}

inline bool ValidateCommonStageShapes(gert::TilingContext* context, int64_t& m)
{
    const auto& xt = context->GetInputShape(0)->GetStorageShape();
    const auto& z1 = context->GetInputShape(1)->GetStorageShape();
    const auto& z2 = context->GetInputShape(2)->GetStorageShape();
    const auto& go = context->GetInputShape(3)->GetStorageShape();
    if (!IsMatrixWithRows(xt, 16) || !IsMatrixWithRows(z1, 23) || !IsMatrixWithRows(z2, 4) || !IsVector(go))
    {
        return false;
    }
    m = go.GetDim(0);
    if (m <= 0 || m > 48000000 || (m % 96) != 0) return false;
    return IsMatrixWithWidth(xt, m) && IsMatrixWithWidth(z1, m) && IsMatrixWithWidth(z2, m);
}

inline bool ReadTableLength(gert::TilingContext* context, size_t index, int64_t& size)
{
    if (context == nullptr || context->GetInputShape(index) == nullptr) return false;
    const auto& shape = context->GetInputShape(index)->GetStorageShape();
    if (!IsVector(shape)) return false;
    size = shape.GetDim(0);
    return true;
}

inline bool CheckTablePeers(gert::TilingContext* context, size_t first, int64_t expected)
{
    for (size_t i = first + 1U; i < first + 3U; ++i)
    {
        int64_t size = 0;
        if (!ReadTableLength(context, i, size) || size != expected) return false;
    }
    return true;
}

inline bool ReadTableSizes(gert::TilingContext* context, size_t first, size_t second, int64_t& p, int64_t& p2,
                           bool requirePadding)
{
    if (!ReadTableLength(context, first, p) || !ReadTableLength(context, second, p2)) return false;
    const int64_t minP = requirePadding ? 8 : 0;
    if (p < minP || p > 1024 || p2 < 0 || p2 > 64) return false;
    if (requirePadding && ((p % 8) != 0 || (p2 % 8) != 0)) return false;
    return CheckTablePeers(context, first, p) && CheckTablePeers(context, second, p2);
}

template <typename TilingData>
inline ge::graphStatus StoreStageTiling(gert::TilingContext* context, int64_t m, int64_t p, int64_t p2,
                                        TilingData& tiling)
{
    const uint32_t blockNum = mace_off_host::GetVectorCoreCount(context);
    tiling.set_blockNum(blockNum);
    tiling.set_mTotal(static_cast<uint32_t>(m));
    tiling.set_mcA(640U);
    tiling.set_mcB(896U);
    tiling.set_pPad(static_cast<uint32_t>(p));
    tiling.set_p2Pad(static_cast<uint32_t>(p2));
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}

}  // namespace mace_sc_bwd_host

#endif  // MACE_SC_BWD_STAGE_UTILS_H_
