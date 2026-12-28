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
#include "radial_basis_batch_host.h"
#include "radial_basis_batch_tiling.h"

TEST(RadialBasisBatchTilingTest, SelectsSpecializedEngines)
{
    RadialBasisBatchTiling t{};
    uint32_t grid = 0U;
    ASSERT_TRUE(rbf_host_plan::BuildPlan(256, 5.0F, 0.5F, 8, 5, 0U, 40, t, grid));
    EXPECT_EQ(t.kind, rbf_host_plan::kKindSingleF32Narrow);
    ASSERT_TRUE(rbf_host_plan::BuildPlan(1024, 5.0F, 0.5F, 16, 5, 0U, 40, t, grid));
    EXPECT_EQ(t.kind, rbf_host_plan::kKindSingleF32Wide);
    ASSERT_TRUE(rbf_host_plan::BuildPlan(256, 8.0F, 0.5F, 16, 5, 1U, 40, t, grid));
    EXPECT_EQ(t.kind, rbf_host_plan::kKindSingleF16);
    ASSERT_TRUE(rbf_host_plan::BuildPlan(65536, 5.0F, 0.5F, 8, 5, 0U, 40, t, grid));
    EXPECT_EQ(t.kind, rbf_host_plan::kKindPipe8F32);
}

TEST(RadialBasisBatchTilingTest, RejectsInvalid)
{
    RadialBasisBatchTiling t{};
    uint32_t grid = 0U;
    EXPECT_FALSE(rbf_host_plan::BuildPlan(0, 5.0F, 0.5F, 8, 5, 0U, 40, t, grid));
    EXPECT_FALSE(rbf_host_plan::BuildPlan(16, 0.5F, 5.0F, 8, 5, 0U, 40, t, grid));
    EXPECT_FALSE(rbf_host_plan::BuildPlan(16, 5.0F, 0.5F, 0, 5, 0U, 40, t, grid));
    EXPECT_NE(aclnnRadialBasisBatchDirect(nullptr, nullptr, nullptr, 16, 5.0F, 0.5F, 8, 5, 0U, nullptr), 0);
}
