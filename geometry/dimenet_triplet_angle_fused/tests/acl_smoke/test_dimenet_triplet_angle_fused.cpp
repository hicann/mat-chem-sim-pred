/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl/acl.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "../../../acl_smoke_helpers.h"
#include "dimenet_triplet_angle_fused_host.h"

using MolecularGeometrySmoke::Check;
using MolecularGeometrySmoke::CopyIn;

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    Check(aclInit(nullptr), "init");
    Check(aclrtSetDevice(device), "device");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "stream");
    const std::vector<float> position{0., 0., 0., 1., 0., 0., 1., 1., 0.};
    const std::vector<int32_t> idxI{0}, idxJ{1}, idxK{2};
    float output = -1.0F;
    void *dPosition = nullptr, *dI = nullptr, *dJ = nullptr, *dK = nullptr, *dOutput = nullptr;
    CopyIn(&dPosition, position.data(), position.size() * sizeof(float));
    CopyIn(&dI, idxI.data(), sizeof(int32_t));
    CopyIn(&dJ, idxJ.data(), sizeof(int32_t));
    CopyIn(&dK, idxK.data(), sizeof(int32_t));
    Check(aclrtMalloc(&dOutput, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "output");
    const uint64_t workspace = aclnnDimeNetTripletAngleFusedGetWorkspaceSize(3, 1);
    if (aclnnDimeNetTripletAngleFused(dPosition, dI, dJ, dK, dOutput, 3, 1, nullptr, workspace, stream) != ACL_SUCCESS)
        return 2;
    Check(aclrtSynchronizeStream(stream), "sync");
    Check(aclrtMemcpy(&output, sizeof(float), dOutput, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "copy out");
    const bool passed = std::fabs(output - 1.5707963F) < 2.0e-4F;
    aclrtFree(dOutput);
    aclrtFree(dK);
    aclrtFree(dJ);
    aclrtFree(dI);
    aclrtFree(dPosition);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return passed ? 0 : 10;
}
