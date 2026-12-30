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

#include <cstdint>

#include "neighbor_list_pbc_fixed_k_tiling.h"

namespace
{

using neighbor_list_pbc_fixed_k::kPathCellList;
using neighbor_list_pbc_fixed_k::kPathSmallResident;
using neighbor_list_pbc_fixed_k::NeighborListTilingPlan;
using neighbor_list_pbc_fixed_k::PlanNeighborListPbcFixedK;

TEST(NeighborListPbcFixedKTilingTest, PlansSmallAndCellListPaths)
{
    NeighborListTilingPlan plan{};
    uint64_t ws = 999ULL;
    ASSERT_TRUE(PlanNeighborListPbcFixedK(8, 103, 64, 5.0F, 40U, &plan, &ws));
    EXPECT_EQ(plan.pathKey, kPathSmallResident);
    EXPECT_EQ(plan.blockDim, 8U);
    EXPECT_EQ(ws, 0ULL);

    ASSERT_TRUE(PlanNeighborListPbcFixedK(1, 100000, 64, 5.0F, 40U, &plan, &ws));
    EXPECT_EQ(plan.pathKey, kPathCellList);
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_GT(ws, 0ULL);
}

TEST(NeighborListPbcFixedKTilingTest, RejectsInvalidArgs)
{
    NeighborListTilingPlan plan{};
    uint64_t ws = 0ULL;
    EXPECT_FALSE(PlanNeighborListPbcFixedK(1, 10, 8, 5.0F, 40U, nullptr, &ws));
    EXPECT_FALSE(PlanNeighborListPbcFixedK(0, 10, 8, 5.0F, 40U, &plan, &ws));
    EXPECT_FALSE(PlanNeighborListPbcFixedK(1, 10, 129, 5.0F, 40U, &plan, &ws));
    EXPECT_FALSE(PlanNeighborListPbcFixedK(1, 10, 8, 2.5F, 40U, &plan, &ws));
    EXPECT_FALSE(PlanNeighborListPbcFixedK(1, 10, 8, 8.5F, 40U, &plan, &ws));
}

}  // namespace
