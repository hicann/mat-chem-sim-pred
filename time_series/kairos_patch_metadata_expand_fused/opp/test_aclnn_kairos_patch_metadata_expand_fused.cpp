/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_kairos_patch_metadata_expand_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* parent_mapping = s.Tensor<int64_t>({1, 2}, {3, 4});
    auto* position_mapping = s.Tensor<int64_t>({1, 2, 2}, {2, 9, 10, 14});
    auto* routing_levels = s.Tensor<int64_t>({1, 2}, {5, 6});
    auto* to_divide = s.Tensor<uint8_t>({1, 2}, {1, 0});
    auto* output_parent = s.Tensor<int64_t>({1, 3});
    auto* output_position = s.Tensor<int64_t>({1, 3, 2});
    auto* output_routing = s.Tensor<int64_t>({1, 3});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnKairosPatchMetadataExpandFusedGetWorkspaceSize(
        parent_mapping, position_mapping, routing_levels, to_divide, 1, 2, 3, output_parent, output_position,
        output_routing, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnKairosPatchMetadataExpandFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<int64_t>(output_parent, {3, 3, 4});
    s.Expect<int64_t>(output_position, {2, 5, 5, 9, 10, 14});
    s.Expect<int64_t>(output_routing, {5, 5, 6});
}
} // namespace

int main() { return opp_smoke::Run(Test); }
