/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "neighbor_list_pbc_fixed_k_host.h"
#include "neighbor_list_pbc_fixed_k_tiling.h"

TEST(NeighborListPbcFixedKTilingTest, SelectsAllEngines)
{
    NeighborListPbcFixedKTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;

    ASSERT_TRUE(pbc_fixedk_host_plan::BuildPlan(1, 1, 8, 5.0F, 20, t, grid, ws));
    EXPECT_EQ(t.kind, pbc_fixedk_host_plan::kKindAtom1);
    EXPECT_EQ(ws, 0U);

    ASSERT_TRUE(pbc_fixedk_host_plan::BuildPlan(2, 10, 8, 3.0F, 20, t, grid, ws));
    EXPECT_EQ(t.kind, pbc_fixedk_host_plan::kKindMicroBatch);

    ASSERT_TRUE(pbc_fixedk_host_plan::BuildPlan(2, 32, 16, 5.0F, 20, t, grid, ws));
    EXPECT_EQ(t.kind, pbc_fixedk_host_plan::kKindDirectTile);

    ASSERT_TRUE(pbc_fixedk_host_plan::BuildPlan(1, 200, 16, 4.0F, 20, t, grid, ws));
    EXPECT_EQ(t.kind, pbc_fixedk_host_plan::kKindMedScan);

    ASSERT_TRUE(pbc_fixedk_host_plan::BuildPlan(1, 2100, 16, 4.0F, 20, t, grid, ws));
    EXPECT_EQ(t.kind, pbc_fixedk_host_plan::kKindCellGrid);
    EXPECT_GT(ws, 0U);
}

TEST(NeighborListPbcFixedKTilingTest, RejectsInvalid)
{
    NeighborListPbcFixedKTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;
    EXPECT_FALSE(pbc_fixedk_host_plan::BuildPlan(0, 10, 8, 3.0F, 20, t, grid, ws));
    EXPECT_FALSE(pbc_fixedk_host_plan::BuildPlan(1, 10, 0, 3.0F, 20, t, grid, ws));
    EXPECT_FALSE(pbc_fixedk_host_plan::BuildPlan(1, 10, 8, -1.0F, 20, t, grid, ws));
    EXPECT_NE(aclnnNeighborListPbcFixedKDirect(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 2, 2, 3.0F, nullptr), 0);
}
