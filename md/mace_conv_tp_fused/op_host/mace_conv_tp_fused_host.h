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

// Sizes are element counts of contiguous buffers:
//   x / gradX   float32 [numEdges, dimIn1]
//   yt / gradYt float32 [numEdges, ytLen]
//   w / gradW   float32 [numEdges, nPaths, 128]
//   out / gradOut float32 [numEdges, dimOut]
//   plan        uint32  [128]      (see mace_conv_tp_fused_tiling.h)
//   idx         uint32  [nIdx]     (nIdx is a multiple of 8)
extern "C" uint64_t aclnnMaceConvTpFusedForwardGetWorkspaceSize(int64_t numEdges, int64_t dimIn1, int64_t dimOut,
                                                                int64_t nPaths, int64_t ytLen, int64_t nIdx);

extern "C" int32_t aclnnMaceConvTpFusedForward(void* x, void* yt, void* w, void* plan, void* idx, void* out,
                                               int64_t numEdges, int64_t dimIn1, int64_t dimOut, int64_t nPaths,
                                               int64_t ytLen, int64_t nIdx, void* workspace, uint64_t workspaceSize,
                                               void* stream);

extern "C" uint64_t aclnnMaceConvTpFusedBackwardGetWorkspaceSize(int64_t numEdges, int64_t dimIn1, int64_t dimOut,
                                                                 int64_t nPaths, int64_t ytLen, int64_t nIdx);

extern "C" int32_t aclnnMaceConvTpFusedBackward(void* gradOut, void* x, void* yt, void* w, void* plan, void* idx,
                                                void* gradX, void* gradW, void* gradYt, int64_t numEdges,
                                                int64_t dimIn1, int64_t dimOut, int64_t nPaths, int64_t ytLen,
                                                int64_t nIdx, void* workspace, uint64_t workspaceSize, void* stream);
