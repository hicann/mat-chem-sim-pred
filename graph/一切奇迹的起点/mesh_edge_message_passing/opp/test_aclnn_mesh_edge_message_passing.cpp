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
#include "aclnn_mesh_edge_message_passing.h"
#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

void RunMeshEdgeMpSmoke(opp_smoke::Session& s)
{
    auto* node = s.Tensor<float>({2, 2}, {1.0F, 0.0F, 0.0F, 2.0F});
    auto* edgeIndex = s.Tensor<int32_t>({2, 1}, {0, 1});
    auto* edgeAttr = s.Tensor<float>({1, 1}, {0.5F});
    auto* we = s.Tensor<float>({5, 1}, {1.0F, 1.0F, 1.0F, 1.0F, 1.0F});
    auto* be = s.Tensor<float>({1}, {0.0F});
    auto* wn = s.Tensor<float>({3, 2}, {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F});
    auto* bn = s.Tensor<float>({2}, {0.0F, 0.0F});
    auto* nodeOut = s.Tensor<float>({2, 2});
    auto* edgeOut = s.Tensor<float>({1, 1});
    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnMeshEdgeMessagePassingGetWorkspaceSize(
        node, edgeIndex, edgeAttr, we, be, wn, bn, 0, true, nodeOut, edgeOut, &wsBytes, &executor),
        "aclnnMeshEdgeMessagePassingGetWorkspaceSize");
    s.Execute(aclnnMeshEdgeMessagePassing, wsBytes, executor);
    s.Expect<float>(edgeOut, {3.5F}, 1e-4);
    s.Expect<float>(nodeOut, {2.0F, 1.0F, 5.5F, 7.5F}, 1e-4);
}

}

int main()
{
    return opp_smoke::Run(RunMeshEdgeMpSmoke);
}
