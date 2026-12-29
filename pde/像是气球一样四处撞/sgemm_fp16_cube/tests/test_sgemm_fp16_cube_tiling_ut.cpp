/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "sgemm_fp16_cube_tiling.h"

namespace
{

using sgemm_fp16_cube::PlanSgemmFp16Cube;
using sgemm_fp16_cube::SgemmFp16CubeTilingPlan;

TEST(SgemmFp16CubeTilingTest, PlansAlignedAndUnalignedShapes)
{
    SgemmFp16CubeTilingPlan plan{};
    uint64_t ws = 0ULL;
    ASSERT_TRUE(PlanSgemmFp16Cube(3, 177, 13, 1000, 11, 7, true, false, &plan, &ws));
    EXPECT_EQ(plan.transA, 1U);
    EXPECT_EQ(plan.transB, 0U);
    EXPECT_GE(ws, static_cast<uint64_t>(3 * (192 * 1008 + 16 * 1008) * 4));
}

TEST(SgemmFp16CubeTilingTest, RejectsInvalidShiftOrDims)
{
    SgemmFp16CubeTilingPlan plan{};
    uint64_t ws = 0ULL;
    EXPECT_FALSE(PlanSgemmFp16Cube(0, 16, 16, 16, 11, 11, false, false, &plan, &ws));
    EXPECT_FALSE(PlanSgemmFp16Cube(1, 16, 16, 16, 12, 11, false, false, &plan, &ws));
    EXPECT_FALSE(PlanSgemmFp16Cube(1, 16, 16, 16, -1, 11, false, false, &plan, &ws));
}

}  // namespace
