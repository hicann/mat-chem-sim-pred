/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "sparse_acl_smoke_helpers.h"

#include <cstdint>
#include <limits>

namespace SpectralSmoke
{
using SparseSmoke::Buffer;
using SparseSmoke::Check;
using SparseSmoke::Session;
using SparseSmoke::Validate;

using BasisWorkspace = uint64_t (*)(int64_t, int64_t, int64_t);
using BasisLaunch = int32_t (*)(void*, void*, void*, void*, void*, int64_t, int64_t, int64_t, void*, uint64_t, void*);

struct BasisApi
{
    BasisWorkspace workspace;
    BasisLaunch launch;
    uint32_t planes;
};

inline std::vector<float> ExpectedBasis(uint32_t planes)
{
    const std::vector<float> first{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> second{3.0F, 4.0F, 1.0F, 2.0F};
    std::vector<float> expected;
    for (uint32_t plane = 0U; plane < planes; ++plane)
    {
        const std::vector<float>& values = plane % 2U == 0U ? first : second;
        expected.insert(expected.end(), values.begin(), values.end());
    }
    return expected;
}

inline int RunBasis(int argc, char** argv, const BasisApi& api)
{
    Session session(argc, argv);
    const std::vector<int32_t> rowPtr{0, 1, 2}, source{1, 0};
    const std::vector<float> norm{1.0F, 1.0F}, features{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> expected = ExpectedBasis(api.planes);
    std::vector<float> output(expected.size(), 0.0F);
    Buffer row(rowPtr.size() * sizeof(int32_t)), sourceData(source.size() * sizeof(int32_t));
    Buffer normData(norm.size() * sizeof(float)), featureData(features.size() * sizeof(float));
    Buffer outputData(output.size() * sizeof(float)), workspace(api.workspace(2, 2, 2));
    row.CopyFrom(rowPtr);
    sourceData.CopyFrom(source);
    normData.CopyFrom(norm);
    featureData.CopyFrom(features);
    const int64_t overflow = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    if (api.launch(row.Data(), sourceData.Data(), normData.Data(), featureData.Data(), outputData.Data(), overflow, 2,
                   2, workspace.Data(), workspace.Size(), session.Stream()) != ACL_ERROR_INVALID_PARAM)
    {
        return 1;
    }
    Check(api.launch(row.Data(), sourceData.Data(), normData.Data(), featureData.Data(), outputData.Data(), 2, 2, 2,
                     workspace.Data(), workspace.Size(), session.Stream()),
          "launch");
    Check(aclrtSynchronizeStream(session.Stream()), "sync");
    outputData.CopyTo(output);
    return Validate(output, expected);
}
}  // namespace SpectralSmoke
