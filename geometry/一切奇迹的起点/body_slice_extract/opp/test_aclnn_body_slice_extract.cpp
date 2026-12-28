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
#include "aclnn_body_slice_extract.h"
#include "../../../../common/inc/opp_smoke.h"

namespace {

std::vector<float> BuildIndexedCube(int64_t d0, int64_t d1, int64_t d2)
{
    std::vector<float> buf(static_cast<size_t>(d0 * d1 * d2), 0.0F);
    for (int64_t i = 0; i < d0 * d1 * d2; ++i) {
        buf[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    }
    return buf;
}

void RunCropSmoke(opp_smoke::Session& session)
{
    const std::vector<float> xHost = BuildIndexedCube(4, 3, 3);
    auto* x = session.Tensor<float>({1, 4, 3, 3}, xHost);
    auto* starts = session.Tensor<int32_t>({1, 3}, {1, 1, 0});
    auto* sizes = session.Tensor<int32_t>({1, 3}, {2, 2, 2});
    auto* steps = session.Tensor<int32_t>({1, 3}, {1, 1, 1});
    auto* y = session.Tensor<float>({1, 2, 2, 2});
    uint64_t wsBytes = 0U;
    aclOpExecutor* executor = nullptr;
    char modeCrop[] = "crop";
    opp_smoke::Check(
        aclnnBodySliceExtractGetWorkspaceSize(x, starts, sizes, steps, modeCrop, 0.0F, y, &wsBytes, &executor),
        "GetWorkspaceSize crop");
    session.Execute(aclnnBodySliceExtract, wsBytes, executor);
    session.Expect<float>(y, {13.0F, 14.0F, 16.0F, 17.0F, 22.0F, 23.0F, 25.0F, 26.0F}, 1e-6);
}

void RunPadSmoke(opp_smoke::Session& session)
{
    const std::vector<float> xHost = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F};
    auto* x = session.Tensor<float>({1, 2, 2, 2}, xHost);
    auto* starts = session.Tensor<int32_t>({1, 3}, {1, 0, 1});
    auto* sizes = session.Tensor<int32_t>({1, 3}, {2, 1, 2});
    auto* steps = session.Tensor<int32_t>({1, 3}, {1, 1, 1});
    auto* y = session.Tensor<float>({1, 2, 1, 2});
    uint64_t wsBytes = 0U;
    aclOpExecutor* executor = nullptr;
    char modePad[] = "pad";
    opp_smoke::Check(
        aclnnBodySliceExtractGetWorkspaceSize(x, starts, sizes, steps, modePad, -1.0F, y, &wsBytes, &executor),
        "GetWorkspaceSize pad");
    session.Execute(aclnnBodySliceExtract, wsBytes, executor);
    session.Expect<float>(y, {6.0F, -1.0F, -1.0F, -1.0F}, 1e-6);
}

void VerifyBodySliceExtract(opp_smoke::Session& session)
{
    RunCropSmoke(session);
    RunPadSmoke(session);
}

}

int main()
{
    return opp_smoke::Run(VerifyBodySliceExtract);
}
