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
#include <iostream>
#include <vector>

#include "../../../../common/inc/acl_example_utils.h"
#include "sliding_window_gather_host.h"

int main(int argc, char** argv)
{
    int device = 0;
    if (!AclExample::ParseDevice(argc, argv, &device))
    {
        return 1;
    }
    AclExample::Runtime runtime(device);
    AclExample::Buffers buffers;

    std::vector<float> x(10U);
    for (size_t i = 0U; i < x.size(); ++i)
    {
        x[i] = static_cast<float>(i);
    }
    std::vector<float> out(12U, -1.0F);
    std::vector<int32_t> index(12U, -1);
    const std::vector<float> expectedOut{0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9};
    const std::vector<int32_t> expectedIdx{0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9};

    void* devX = buffers.Copy(x);
    void* devOut = buffers.Allocate(out.size() * sizeof(float));
    void* devIdx = buffers.Allocate(index.size() * sizeof(int32_t));
    const uint64_t wsBytes = aclnnSlidingWindowGatherGetWorkspaceSize(10, 1, 4, 3, 1);
    void* workspace = buffers.Allocate(wsBytes);

    AclExample::Check(
        aclnnSlidingWindowGather(devX, devOut, devIdx, 10, 1, 4, 3, 1, workspace, wsBytes, runtime.Stream()),
        "aclnnSlidingWindowGather");
    AclExample::CopyOut(&out, devOut, runtime.Stream());
    AclExample::CopyOut(&index, devIdx, runtime.Stream());

    if (!AclExample::Matches(out, expectedOut, 0.0F) || index != expectedIdx)
    {
        std::cerr << "SlidingWindowGather direct example mismatch\n";
        return 1;
    }
    return 0;
}
