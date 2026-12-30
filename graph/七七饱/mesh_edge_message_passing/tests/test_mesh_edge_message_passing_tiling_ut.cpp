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

#include "mesh_edge_message_passing_tiling.h"

namespace
{

using mesh_edge_message_passing::MeshEdgeMessagePassingTilingPlan;
using mesh_edge_message_passing::PlanMeshEdgeMessagePassing;

TEST(MeshEdgeMessagePassingTilingTest, PlansSingleCoreForUnalignedEdgeDim)
{
    MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t ws = 0ULL;
    ASSERT_TRUE(PlanMeshEdgeMessagePassing(64, 256, 36, 20, 0, true, 16U, &plan, &ws));
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_EQ(plan.act, 0U);
    EXPECT_EQ(plan.residual, 1U);
    EXPECT_GE(ws, static_cast<uint64_t>(64 * 20 * 4));
}

TEST(MeshEdgeMessagePassingTilingTest, PlansMultiCoreForAlignedLargeGraph)
{
    MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t ws = 0ULL;
    ASSERT_TRUE(PlanMeshEdgeMessagePassing(1024, 4096, 64, 64, 1, false, 16U, &plan, &ws));
    EXPECT_EQ(plan.blockDim, 16U);
    EXPECT_EQ(plan.act, 1U);
    EXPECT_EQ(plan.residual, 0U);
    EXPECT_EQ(ws, static_cast<uint64_t>(1024 * 64 * 4));
}

TEST(MeshEdgeMessagePassingTilingTest, RejectsInvalidDimsAndAct)
{
    MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t ws = 0ULL;
    EXPECT_FALSE(PlanMeshEdgeMessagePassing(0, 8, 16, 16, 0, true, 16U, &plan, &ws));
    EXPECT_FALSE(PlanMeshEdgeMessagePassing(8, 0, 16, 16, 0, true, 16U, &plan, &ws));
    EXPECT_FALSE(PlanMeshEdgeMessagePassing(8, 8, 257, 16, 0, true, 16U, &plan, &ws));
    EXPECT_FALSE(PlanMeshEdgeMessagePassing(8, 8, 16, 16, 2, true, 16U, &plan, &ws));
}

}  // namespace
