/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "acl/acl.h"
#include "aclnn_sgemm_fp16_cube.h"
#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

void VerifySmoke(opp_smoke::Session& s)
{
    const std::vector<float> hA = {1.000244140625f, 0.5f, -0.25f, 2.0f};
    const std::vector<float> hB = {1.0f, -1.0f, 0.5f, 0.25f};
    const std::vector<float> expected = {
        1.000244140625f * 1.0f + 0.5f * 0.5f,
        1.000244140625f * (-1.0f) + 0.5f * 0.25f,
        (-0.25f) * 1.0f + 2.0f * 0.5f,
        (-0.25f) * (-1.0f) + 2.0f * 0.25f
    };
    auto* a = s.Tensor<float>({1, 2, 2}, hA);
    auto* b = s.Tensor<float>({1, 2, 2}, hB);
    auto* c = s.Tensor<float>({1, 2, 2});
    uint64_t wsBytes = 0ULL;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnSgemmFp16CubeGetWorkspaceSize(a, b, 11, 11, false, false, c, &wsBytes, &executor),
        "GetWorkspaceSize");
    s.Execute(aclnnSgemmFp16Cube, wsBytes, executor);
    s.Expect<float>(c, expected, 1e-5);
}

}

int main()
{
    return opp_smoke::Run(VerifySmoke);
}
