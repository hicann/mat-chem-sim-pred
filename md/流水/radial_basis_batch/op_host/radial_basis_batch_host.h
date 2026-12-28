/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RADIAL_BASIS_BATCH_HOST_H_
#define RADIAL_BASIS_BATCH_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnRadialBasisBatchDirect(
    void* d, void* idx, void* rbf, uint64_t nEdges, float rC, float rMin,
    int64_t nB, int64_t p, uint32_t isFp16, void* stream);

#endif  // RADIAL_BASIS_BATCH_HOST_H_
