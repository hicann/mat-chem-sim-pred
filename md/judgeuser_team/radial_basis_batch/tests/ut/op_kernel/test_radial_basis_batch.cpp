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
#include "radial_basis_batch_tiling.h"

TEST(RadialBasisBatchTilingTest, ValidFp32AndFp16)
{
    rbf_tiling::Params p;
    ASSERT_TRUE(rbf_tiling::ValidateAndCompute(2, 16, 8, 0, 5.0f, 0.5f, 8, 5, 20, p));
    EXPECT_EQ(p.totalSlots, 256);
    ASSERT_TRUE(rbf_tiling::ValidateAndCompute(2, 16, 8, 1, 8.0f, 0.5f, 16, 4, 20, p));
    EXPECT_EQ(p.dtype, 1);
}

TEST(RadialBasisBatchTilingTest, RejectsInvalid)
{
    rbf_tiling::Params p;
    EXPECT_FALSE(rbf_tiling::ValidateAndCompute(1, 1, 1, 2, 5.0f, 0.5f, 8, 5, 20, p));
    EXPECT_FALSE(rbf_tiling::ValidateAndCompute(1, 1, 1, 0, 0.5f, 0.5f, 8, 5, 20, p));
    EXPECT_FALSE(rbf_tiling::ValidateAndCompute(1, 1, 1, 0, 5.0f, 0.5f, 0, 5, 20, p));
    EXPECT_FALSE(rbf_tiling::ValidateAndCompute(1, 1, 1, 0, 5.0f, 0.5f, 17, 5, 20, p));
    EXPECT_FALSE(rbf_tiling::ValidateAndCompute(1, 1, 1, 0, 5.0f, 0.5f, 8, 3, 20, p));
}
