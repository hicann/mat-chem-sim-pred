/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MD_CG_TENSOR_PRODUCT_TILING_H
#define MD_CG_TENSOR_PRODUCT_TILING_H

#include <cstdint>

namespace cg_tensor_product
{

constexpr int64_t kMaxRows = 1000000;
constexpr int64_t kMaxPaths = 128;
constexpr int64_t kMaxLIn = 3;
constexpr int64_t kMaxLoDim = 9;
constexpr int64_t kMaxOutWidth = 25;
constexpr uint32_t kDefaultMaxCores = 40U;

struct CgTensorProductTilingPlan
{
    uint32_t rows;
    uint32_t numPaths;
    uint32_t wLoDim;
    uint32_t d1;
    uint32_t d2;
    uint32_t aCols;
    uint32_t bCols;
    uint32_t outWidth;
    uint32_t blockDim;
};

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline bool ValidateCgArgs(int64_t rows, int64_t numPaths, int64_t wLoDim, int64_t l1, int64_t l2, int64_t aCols,
                           int64_t bCols, int64_t outWidth)
{
    if (rows < 1 || rows > kMaxRows || numPaths < 0 || numPaths > kMaxPaths)
    {
        return false;
    }
    if (l1 < 0 || l1 > kMaxLIn || l2 < 0 || l2 > kMaxLIn)
    {
        return false;
    }
    const int64_t d1 = 2 * l1 + 1;
    const int64_t d2 = 2 * l2 + 1;
    if (aCols < d1 || bCols < d2 || aCols > 64 || bCols > 64)
    {
        return false;
    }
    if (numPaths == 0)
    {
        return outWidth == 0;
    }
    return wLoDim >= 1 && wLoDim <= kMaxLoDim && outWidth >= 1 && outWidth <= kMaxOutWidth;
}

inline bool PlanCgTensorProduct(int64_t rows, int64_t numPaths, int64_t wLoDim, int64_t l1, int64_t l2, int64_t aCols,
                                int64_t bCols, int64_t outWidth, uint32_t availableCores,
                                CgTensorProductTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U ||
        !ValidateCgArgs(rows, numPaths, wLoDim, l1, l2, aCols, bCols, outWidth))
    {
        return false;
    }
    *plan = CgTensorProductTilingPlan{};
    plan->rows = static_cast<uint32_t>(rows);
    plan->numPaths = static_cast<uint32_t>(numPaths);
    plan->wLoDim = static_cast<uint32_t>(wLoDim);
    plan->d1 = static_cast<uint32_t>(2 * l1 + 1);
    plan->d2 = static_cast<uint32_t>(2 * l2 + 1);
    plan->aCols = static_cast<uint32_t>(aCols);
    plan->bCols = static_cast<uint32_t>(bCols);
    plan->outWidth = static_cast<uint32_t>(outWidth);

    if (plan->numPaths == 0U || plan->outWidth == 0U)
    {
        plan->blockDim = 1U;
        return true;
    }
    const uint32_t maxCores = MinU32(availableCores, 24U);
    const uint32_t groups = (plan->rows + 127U) >> 7;
    plan->blockDim = MinU32(maxCores, (groups > 0U) ? groups : 1U);
    return true;
}

}  // namespace cg_tensor_product

#endif  // MD_CG_TENSOR_PRODUCT_TILING_H
