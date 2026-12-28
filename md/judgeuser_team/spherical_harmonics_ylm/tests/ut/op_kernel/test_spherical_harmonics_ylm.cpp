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
#include "spherical_harmonics_ylm_tiling.h"

TEST(SphericalHarmonicsYlmTilingTest, BasicAndLmaxBounds)
{
    ylm_tiling::Params p;
    ASSERT_TRUE(ylm_tiling::ValidateAndCompute(2, 16, 8, 3, 4, 20, p));
    EXPECT_EQ(p.totalDirs, 256U);
    EXPECT_EQ(p.outC, 25U);
}

TEST(SphericalHarmonicsYlmTilingTest, RejectsInvalid)
{
    ylm_tiling::Params p;
    EXPECT_FALSE(ylm_tiling::ValidateAndCompute(1, 1, 1, 2, 3, 20, p));
    EXPECT_FALSE(ylm_tiling::ValidateAndCompute(1, 1, 1, 3, -1, 20, p));
    EXPECT_FALSE(ylm_tiling::ValidateAndCompute(1, 1, 1, 3, 5, 20, p));
    EXPECT_FALSE(ylm_tiling::ValidateAndCompute(0, 1, 1, 3, 3, 20, p));
}
