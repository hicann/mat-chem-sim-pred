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

#ifndef ACLNN_LJ_FORCE_DIRECT_H
#define ACLNN_LJ_FORCE_DIRECT_H

#include <cstdint>

extern "C" int32_t aclnnLJForceDirect(void* positionsAddr, void* forcesAddr, void* energyAddr,
                                     int32_t numAtoms, float epsilon, float sigma, float cutoff,
                                     void* workspaceAddr, uint64_t workspaceSize, void* stream);

extern "C" uint64_t aclnnLJForceGetWorkspaceSize(int32_t numAtoms);

#endif
