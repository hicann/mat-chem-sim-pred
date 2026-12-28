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
#include "aclnn_neighbor_list_pbc_fixed_k.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace qiji_nl_smoke {

void RunNlSmoke(opp_smoke::Session& s) {
    auto* pos = s.Tensor<float>({1, 3, 3}, {
        0.5f, 5.0f, 5.0f,
        9.5f, 5.0f, 5.0f,
        2.5f, 5.0f, 5.0f
    });
    auto* box = s.Tensor<float>({1, 3, 3}, {
        10.0f, 0.0f, 0.0f,
        0.0f, 10.0f, 0.0f,
        0.0f, 0.0f, 10.0f
    });
    auto* idx = s.Tensor<int32_t>({1, 3, 2});
    auto* dist = s.Tensor<float>({1, 3, 2});
    auto* num = s.Tensor<int32_t>({1, 3});
    uint64_t bytes = 0ULL;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnNeighborListPbcFixedKGetWorkspaceSize(
        pos, box, 3.5, 2, idx, dist, num, &bytes, &executor),
        "aclnnNeighborListPbcFixedKGetWorkspaceSize");
    s.Execute(aclnnNeighborListPbcFixedK, bytes, executor);
    s.Expect<int32_t>(idx, {1, 2, 0, 2, 0, 1});
    s.Expect<float>(dist, {1.0f, 2.0f, 1.0f, 3.0f, 2.0f, 3.0f}, 1e-4);
    s.Expect<int32_t>(num, {2, 2, 2});
}

}

int main() {
    return opp_smoke::Run(qiji_nl_smoke::RunNlSmoke);
}
