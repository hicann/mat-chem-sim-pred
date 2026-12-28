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
#include "mesh_edge_message_passing_host.h"
#include "mesh_edge_message_passing_tiling.h"

TEST(MeshEdgeMessagePassingTilingTest, SelectsSpecializedEngines)
{
    MeshEdgeMessagePassingTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;

    ASSERT_TRUE(mesh_mp_host_plan::BuildPlan(8, 8, 16, 16, 0, true, 20, t, grid, ws));
    EXPECT_EQ(t.kind, mesh_mp_host_plan::kD16Micro);
    EXPECT_EQ(ws, 0U);

    ASSERT_TRUE(mesh_mp_host_plan::BuildPlan(16, 300, 16, 16, 1, false, 20, t, grid, ws));
    EXPECT_EQ(t.kind, mesh_mp_host_plan::kD16Cube);
    EXPECT_GT(ws, 0U);

    ASSERT_TRUE(mesh_mp_host_plan::BuildPlan(480, 640, 64, 64, 0, true, 20, t, grid, ws));
    EXPECT_EQ(t.kind, mesh_mp_host_plan::kD64DstLocal);

    ASSERT_TRUE(mesh_mp_host_plan::BuildPlan(1024, 8192, 64, 64, 0, true, 20, t, grid, ws));
    EXPECT_EQ(t.kind, mesh_mp_host_plan::kD64Stream);
    EXPECT_GT(ws, 0U);
}

TEST(MeshEdgeMessagePassingTilingTest, RejectsInvalid)
{
    MeshEdgeMessagePassingTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;
    EXPECT_FALSE(mesh_mp_host_plan::BuildPlan(0, 8, 16, 16, 0, true, 20, t, grid, ws));
    EXPECT_FALSE(mesh_mp_host_plan::BuildPlan(8, 8, 16, 16, 2, true, 20, t, grid, ws));
    EXPECT_NE(aclnnMeshEdgeMessagePassingDirect(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, nullptr, 2, 1, 1, 1, 0, true, nullptr), 0);
}
