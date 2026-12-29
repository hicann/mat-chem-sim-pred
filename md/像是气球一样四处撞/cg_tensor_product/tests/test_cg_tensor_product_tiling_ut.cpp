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

#include "cg_tensor_product_tiling.h"

namespace
{

using cg_tensor_product::CgTensorProductTilingPlan;
using cg_tensor_product::PlanCgTensorProduct;

TEST(CgTensorProductTilingTest, PlansValidConfigs)
{
    CgTensorProductTilingPlan plan{};
    ASSERT_TRUE(PlanCgTensorProduct(4, 0, 3, 1, 0, 3, 1, 0, 40U, &plan));
    EXPECT_EQ(plan.blockDim, 1U);

    ASSERT_TRUE(PlanCgTensorProduct(100000, 128, 9, 3, 3, 7, 7, 25, 40U, &plan));
    EXPECT_EQ(plan.blockDim, 24U);
    EXPECT_EQ(plan.d1, 7U);
    EXPECT_EQ(plan.d2, 7U);
}

TEST(CgTensorProductTilingTest, RejectsInvalidArgs)
{
    CgTensorProductTilingPlan plan{};
    EXPECT_FALSE(PlanCgTensorProduct(16, 2, 5, 1, 1, 3, 3, 6, 40U, nullptr));
    EXPECT_FALSE(PlanCgTensorProduct(0, 2, 5, 1, 1, 3, 3, 6, 40U, &plan));
    EXPECT_FALSE(PlanCgTensorProduct(16, 129, 5, 1, 1, 3, 3, 6, 40U, &plan));
    EXPECT_FALSE(PlanCgTensorProduct(16, 2, 5, 4, 1, 9, 3, 6, 40U, &plan));
    EXPECT_FALSE(PlanCgTensorProduct(16, 0, 3, 1, 0, 3, 1, 1, 40U, &plan));
}

}  // namespace
