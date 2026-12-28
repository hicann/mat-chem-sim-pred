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
#include "fft3d_batch_complex_host.h"
#include "fft3d_batch_complex_tiling.h"

TEST(Fft3dBatchComplexTilingTest, DualKeyDispatch)
{
    Fft3dBatchComplexTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 0ULL;

    ASSERT_TRUE(fft3d_host_plan::BuildPlan(1, 4, 1, 1, false, 0, 7, 40, t, grid, key));
    EXPECT_EQ(t.kind, fft3d_host_plan::kLine4);
    EXPECT_EQ(key, fft3d_host_plan::kTilingKeyMix11);

    ASSERT_TRUE(fft3d_host_plan::BuildPlan(2, 8, 8, 8, false, 0, 7, 40, t, grid, key));
    EXPECT_EQ(t.kind, fft3d_host_plan::kVol8B);
    EXPECT_EQ(key, fft3d_host_plan::kTilingKeyMix11);

    ASSERT_TRUE(fft3d_host_plan::BuildPlan(1, 64, 64, 64, false, 0, 7, 40, t, grid, key));
    EXPECT_EQ(t.kind, fft3d_host_plan::kC64);
    EXPECT_EQ(key, fft3d_host_plan::kTilingKeyMix12);

    ASSERT_TRUE(fft3d_host_plan::BuildPlan(2, 5, 6, 7, true, 2, 7, 40, t, grid, key));
    EXPECT_EQ(t.kind, fft3d_host_plan::kGen);
    EXPECT_EQ(key, fft3d_host_plan::kTilingKeyMix12);
}

TEST(Fft3dBatchComplexTilingTest, RejectsInvalid)
{
    Fft3dBatchComplexTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 0ULL;
    EXPECT_FALSE(fft3d_host_plan::BuildPlan(0, 4, 4, 4, false, 0, 7, 40, t, grid, key));
    EXPECT_FALSE(fft3d_host_plan::BuildPlan(1, 4, 4, 4, false, 3, 7, 40, t, grid, key));
    EXPECT_NE(aclnnFft3dBatchComplexDirect(nullptr, nullptr, 1, 4, 1, 1, false, 0, 7, nullptr), 0);
}
