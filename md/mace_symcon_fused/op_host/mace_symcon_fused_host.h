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
//   xt / gradXt        float32 [16, numRows, 128]         component-major node features
//   eoff               int32   [nElem + 1]                row range of every element, rows sorted by element
//   a                  float32 [nElem, dOut, 968, 8, 128] coefficients in monomial order
//   out / gradOut      float32 [numRows, dOut, 128]
extern "C" uint64_t aclnnMaceSymconFusedForwardGetWorkspaceSize(int64_t numRows, int64_t nElem, int64_t dOut);

extern "C" int32_t aclnnMaceSymconFusedForward(void* xt, void* eoff, void* a, void* out, int64_t numRows, int64_t nElem,
                                               int64_t dOut, void* workspace, uint64_t workspaceSize, void* stream);

extern "C" uint64_t aclnnMaceSymconFusedBackwardGetWorkspaceSize(int64_t numRows, int64_t nElem, int64_t dOut);

extern "C" int32_t aclnnMaceSymconFusedBackward(void* xt, void* gradOut, void* eoff, void* a, void* gradXt,
                                                int64_t numRows, int64_t nElem, int64_t dOut, void* workspace,
                                                uint64_t workspaceSize, void* stream);
