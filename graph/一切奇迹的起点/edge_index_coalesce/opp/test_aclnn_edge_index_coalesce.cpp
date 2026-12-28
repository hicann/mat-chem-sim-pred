/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_edge_index_coalesce.h"
#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

void RunEdgeCoalesceSmoke(opp_smoke::Session& s)
{
    auto* src = s.Tensor<int32_t>({3}, {0, 0, 3});
    auto* dst = s.Tensor<int32_t>({3}, {1, 1, 2});
    auto* attr = s.Tensor<float>({3, 1}, {1.0F, 2.0F, 5.0F});
    auto* outSrc = s.Tensor<int32_t>({2});
    auto* outDst = s.Tensor<int32_t>({2});
    auto* outAttr = s.Tensor<float>({2, 1});
    auto* inverse = s.Tensor<int32_t>({3});
    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnEdgeIndexCoalesceGetWorkspaceSize(
        src, dst, attr, 4, outSrc, outDst, outAttr, inverse, &wsBytes, &executor),
        "aclnnEdgeIndexCoalesceGetWorkspaceSize");
    s.Execute(aclnnEdgeIndexCoalesce, wsBytes, executor);
    s.Expect<int32_t>(outSrc, {0, 3});
    s.Expect<int32_t>(outDst, {1, 2});
    s.Expect<float>(outAttr, {3.0F, 5.0F}, 1e-5);
    s.Expect<int32_t>(inverse, {0, 0, 1});
}

}

int main()
{
    return opp_smoke::Run(RunEdgeCoalesceSmoke);
}
