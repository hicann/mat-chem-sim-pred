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
#include "aclnn_cg_tensor_product.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace qiji_cg_smoke {

static void RunCgSmokeTest(opp_smoke::Session& sess)
{
    const std::vector<float> aHost = {1.0f, 2.0f, 3.0f};
    const std::vector<float> bHost = {0.5f};
    std::vector<float> wHost(18, 0.0f);
    wHost[0] = 1.0f;
    wHost[4] = 2.0f;
    wHost[8] = 3.0f;
    wHost[9] = 1.0f;
    wHost[13] = 2.0f;
    wHost[17] = 3.0f;
    const std::vector<int32_t> pathHost = {1, 0, 0, 0, 1, 0, 0, 0};

    aclTensor* aTensor = sess.Tensor<float>({1, 3}, aHost);
    aclTensor* bTensor = sess.Tensor<float>({1, 1}, bHost);
    aclTensor* wTensor = sess.Tensor<float>({2, 3, 3, 1}, wHost);
    aclTensor* pathTensor = sess.Tensor<int32_t>({2, 4}, pathHost);
    aclTensor* outTensor = sess.Tensor<float>({1, 3});

    uint64_t wsBytes = 0ULL;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnCgTensorProductGetWorkspaceSize(
            aTensor, bTensor, wTensor, pathTensor, 1, 0, outTensor, &wsBytes, &executor),
        "aclnnCgTensorProductGetWorkspaceSize");
    sess.Execute(aclnnCgTensorProduct, wsBytes, executor);
    sess.Expect<float>(outTensor, {1.0f, 4.0f, 9.0f}, 1.0e-4);
}

}

int main()
{
    return opp_smoke::Run(qiji_cg_smoke::RunCgSmokeTest);
}
