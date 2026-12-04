/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * @author Liu Fei (@Magic_LF)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"

#include "../../../common/inc/acl_example_utils.h"
#include "../op_host/aclnn_lj_force_direct.h"

static std::vector<float> MakeCubicLattice()
{
    constexpr int32_t side = 4;
    constexpr float spacing = 4.0f;
    std::vector<float> positions;
    positions.reserve(static_cast<size_t>(side) * side * side * 3);
    for (int32_t i = 0; i < side; ++i) {
        for (int32_t j = 0; j < side; ++j) {
            for (int32_t k = 0; k < side; ++k) {
                positions.insert(positions.end(), {i * spacing, j * spacing, k * spacing});
            }
        }
    }
    return positions;
}

int main()
{
    constexpr int32_t coreCount = 32;
    constexpr int32_t coreStride = 8;
    constexpr float epsilon = 0.0103f;  // eV (Argon)
    constexpr float sigma = 3.4f;       // Angstrom
    constexpr float cutoff = 10.0f;     // Angstrom

    AclExample::Runtime runtime(0);
    AclExample::Buffers buffers;
    const auto positions = MakeCubicLattice();
    const auto numAtoms = static_cast<int32_t>(positions.size() / 3);
    std::vector<float> forces(positions.size());
    // CWE-120 fix: hold every core's padded energy slot during the readback.
    std::vector<float> energy(coreCount * coreStride);
    const uint64_t workspaceSize = aclnnLJForceGetWorkspaceSize(numAtoms);
    void* posDevice = buffers.Copy(positions);
    void* forcesDevice = buffers.Allocate((forces.size() + energy.size()) * sizeof(float));
    void* energyDevice = buffers.Allocate(energy.size() * sizeof(float));
    void* workspace = buffers.Allocate(workspaceSize);
    AclExample::Check(aclnnLJForceDirect(posDevice, forcesDevice, energyDevice, numAtoms, epsilon, sigma, cutoff,
                                         workspace, workspaceSize, runtime.Stream()), "aclnnLJForceDirect");
    AclExample::CopyOut(&forces, forcesDevice, runtime.Stream());
    AclExample::CopyOutput(&energy, energyDevice);

    float totalEnergy = 0.0f;
    for (int i = 0; i < coreCount; ++i) {
        totalEnergy += energy[i * coreStride];
    }
    printf("Total potential energy: %f eV\n", totalEnergy);
    printf("First atom force: (%f, %f, %f) eV/A\n", forces[0], forces[1], forces[2]);
    printf("LJForceFused test completed successfully.\n");
    return 0;
}
