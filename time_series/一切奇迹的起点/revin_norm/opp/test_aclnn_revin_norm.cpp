/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>
#include "acl/acl.h"
#include "aclnn_revin_norm.h"
#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

void RnVerifyBasicCase(opp_smoke::Session& sess)
{
    auto* xTen = sess.Tensor<float>({1, 2, 1}, {1.0F, 3.0F});
    auto* gammaTen = sess.Tensor<float>({1}, {1.0F});
    auto* betaTen = sess.Tensor<float>({1}, {0.0F});
    auto* yTen = sess.Tensor<float>({1, 2, 1});
    auto* meanTen = sess.Tensor<float>({1, 1});
    auto* stdTen = sess.Tensor<float>({1, 1});
    uint64_t wsBytes = 0;
    aclOpExecutor* execHandle = nullptr;
    opp_smoke::Check(
        aclnnRevinNormGetWorkspaceSize(
            xTen, gammaTen, betaTen, 1e-5F, false, yTen, meanTen, stdTen, &wsBytes, &execHandle),
        "aclnnRevinNormGetWorkspaceSize");
    sess.Execute(aclnnRevinNorm, wsBytes, execHandle);
    const float invDen = 1.0F / (1.0F + 1e-5F);
    sess.Expect<float>(yTen, {-invDen, invDen}, 1e-4);
    sess.Expect<float>(meanTen, {2.0F}, 1e-4);
    sess.Expect<float>(stdTen, {1.0F}, 1e-4);
}

void RnVerifyAffineCase(opp_smoke::Session& sess)
{
    auto* xTen = sess.Tensor<float>({1, 2, 2}, {1.0F, 2.0F, 3.0F, 6.0F});
    auto* gammaTen = sess.Tensor<float>({2}, {2.0F, 0.5F});
    auto* betaTen = sess.Tensor<float>({2}, {1.0F, -1.0F});
    auto* yTen = sess.Tensor<float>({1, 2, 2});
    auto* meanTen = sess.Tensor<float>({1, 2});
    auto* stdTen = sess.Tensor<float>({1, 2});
    uint64_t wsBytes = 0;
    aclOpExecutor* execHandle = nullptr;
    opp_smoke::Check(
        aclnnRevinNormGetWorkspaceSize(
            xTen, gammaTen, betaTen, 1e-5F, true, yTen, meanTen, stdTen, &wsBytes, &execHandle),
        "aclnnRevinNormGetWorkspaceSize");
    sess.Execute(aclnnRevinNorm, wsBytes, execHandle);
    const float invC0 = 1.0F / (1.0F + 1e-5F);
    const float invC1 = 2.0F / (2.0F + 1e-5F);
    const std::vector<float> expY = {
        -invC0 * 2.0F + 1.0F,
        -invC1 * 0.5F - 1.0F,
        invC0 * 2.0F + 1.0F,
        invC1 * 0.5F - 1.0F
    };
    sess.Expect<float>(yTen, expY, 1e-4);
    sess.Expect<float>(meanTen, {2.0F, 4.0F}, 1e-4);
    sess.Expect<float>(stdTen, {1.0F, 2.0F}, 1e-4);
}

void RunRevinNormOppSmoke(opp_smoke::Session& sess)
{
    RnVerifyBasicCase(sess);
    RnVerifyAffineCase(sess);
}

}

int main()
{
    return opp_smoke::Run(RunRevinNormOppSmoke);
}
