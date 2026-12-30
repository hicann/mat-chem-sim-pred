/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../../../pointnet2_geometry_example_common.h"
#include "body_slice_extract_host.h"

int main(int argc, char** argv)
{
    int device = 0;
    if (!PointNet2GeometryExample::ParseDevice(argc, argv, &device))
    {
        return 1;
    }
    PointNet2GeometryExample::Runtime runtime(device);
    PointNet2GeometryExample::Buffers buffers;

    std::vector<float> x(24U);
    for (size_t i = 0U; i < x.size(); ++i)
    {
        x[i] = static_cast<float>(i);
    }
    const std::vector<int32_t> starts{0, -1, 3};
    const std::vector<int32_t> sizes{2, 2, 2};
    const std::vector<int32_t> steps{1, -1, -2};
    std::vector<float> y(8U, 0.0F);
    const std::vector<float> expected{11.0F, 9.0F, 7.0F, 5.0F, 23.0F, 21.0F, 19.0F, 17.0F};

    void* devX = buffers.Copy(x);
    void* devStarts = buffers.Copy(starts);
    void* devSizes = buffers.Copy(sizes);
    void* devSteps = buffers.Copy(steps);
    void* devY = buffers.Allocate(y.size() * sizeof(float));
    const uint64_t workspaceSize = aclnnBodySliceExtractGetWorkspaceSize(1, 2, 3, 4, 2, 2, 2);
    void* workspace = buffers.Allocate(workspaceSize);

    PointNet2GeometryExample::Check(
        aclnnBodySliceExtract(devX, devStarts, devSizes, devSteps, devY, 1, 2, 3, 4, 2, 2, 2, kBodySliceModeCrop, 0.0F,
                              kBodySliceDtypeFloat32, workspace, workspaceSize, runtime.Stream()),
        "aclnnBodySliceExtract");
    buffers.CopyOut(&y, devY, runtime.Stream());

    for (size_t i = 0U; i < expected.size(); ++i)
    {
        if (std::fabs(y[i] - expected[i]) > 1e-6F)
        {
            std::cerr << "Mismatch at " << i << ": got " << y[i] << ", expected " << expected[i] << '\n';
            return 1;
        }
    }
    return 0;
}
