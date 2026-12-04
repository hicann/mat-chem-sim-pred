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
#include <cstdint>
extern "C" uint64_t aclnnGemNetQuadrupletGeometryFusedGetWorkspaceSize(int64_t nodes, int64_t edges,
                                                                       int64_t interactionEdges, int64_t quadruplets,
                                                                       int64_t intermediateCa, int64_t intermediateDb);
extern "C" int32_t aclnnGemNetQuadrupletGeometryFused(
    void* position, void* sourceIndex, void* targetIndex, void* interactionSource, void* interactionTarget,
    void* reduceCa, void* expandDb, void* reduceIntermediateCa, void* expandIntermediateDb, void* reduceIntermediateAb,
    void* expandIntermediateAb, void* angleCab, void* angleAbd, void* thetaCabd, int64_t nodes, int64_t edges,
    int64_t interactionEdges, int64_t quadruplets, int64_t intermediateCa, int64_t intermediateDb, void* workspace,
    uint64_t workspaceSize, void* stream);
