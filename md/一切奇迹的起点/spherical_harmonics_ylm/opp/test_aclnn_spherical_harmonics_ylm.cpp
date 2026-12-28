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
#include "aclnn_spherical_harmonics_ylm.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace qiji_sh_smoke {

static void VerifyYlmCase(
    opp_smoke::Session& sess,
    const std::vector<int64_t>& dirShape,
    int64_t lmaxVal,
    const std::vector<float>& dirVals,
    const std::vector<float>& expVals)
{
    const int64_t numCh = (lmaxVal + 1) * (lmaxVal + 1);
    const std::vector<int64_t> outShape = {dirShape[0], dirShape[1], dirShape[2], numCh};
    aclTensor* dirT = sess.Tensor<float>(dirShape, dirVals);
    aclTensor* ylmT = sess.Tensor<float>(outShape);
    uint64_t wsBytes = 0ULL;
    aclOpExecutor* exec = nullptr;
    opp_smoke::Check(
        aclnnSphericalHarmonicsYlmGetWorkspaceSize(dirT, lmaxVal, ylmT, &wsBytes, &exec),
        "aclnnSphericalHarmonicsYlmGetWorkspaceSize");
    sess.Execute(aclnnSphericalHarmonicsYlm, wsBytes, exec);
    sess.Expect<float>(ylmT, expVals, 1.0e-4);
}

static void ExecuteShSmoke(opp_smoke::Session& sess)
{
    constexpr float kY00 = 0.28209479177f;
    constexpr float kY10 = 0.48860251190f;
    constexpr float kY20 = 0.63078313050f;
    constexpr float kY30 = 0.74635266518f;
    constexpr float kY40 = 0.84628437532f;

    VerifyYlmCase(sess, {1, 1, 1, 3}, 0, {0.0f, 0.0f, 1.0f}, {kY00});
    VerifyYlmCase(
        sess, {1, 2, 1, 3}, 1,
        {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f},
        {kY00, 0.0f, kY10, 0.0f, kY00, 0.0f, 0.0f, kY10});
    VerifyYlmCase(
        sess, {1, 1, 1, 3}, 2, {0.0f, 0.0f, 1.0f},
        {kY00, 0.0f, kY10, 0.0f, 0.0f, 0.0f, kY20, 0.0f, 0.0f});
    VerifyYlmCase(
        sess, {1, 2, 1, 3}, 3,
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f},
        {
            kY00, 0.0f, kY10, 0.0f, 0.0f, 0.0f, kY20, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, kY30, 0.0f, 0.0f, 0.0f,
            kY00, 0.0f, -kY10, 0.0f, 0.0f, 0.0f, kY20, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, -kY30, 0.0f, 0.0f, 0.0f
        });
    std::vector<float> expL4(25, 0.0f);
    expL4[0] = kY00;
    expL4[2] = kY10;
    expL4[6] = kY20;
    expL4[12] = kY30;
    expL4[20] = kY40;
    VerifyYlmCase(sess, {1, 1, 1, 3}, 4, {0.0f, 0.0f, 1.0f}, expL4);
}

}

int main()
{
    return opp_smoke::Run(qiji_sh_smoke::ExecuteShSmoke);
}
