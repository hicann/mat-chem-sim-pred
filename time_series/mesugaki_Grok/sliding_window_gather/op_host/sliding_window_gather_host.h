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

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Direct-launch C ABI for strided/dilated sliding window extraction.
 *
 * @param x                Device pointer to input sequence [N, C] (FP32).
 * @param out              Device pointer to output windows [P, win, C] (FP32).
 * @param index            Device pointer to source time indices [P, win] (INT32).
 * @param numSteps         Sequence length N in [0, 16777216].
 * @param channels         Channel count C in [1, 256], N * C <= 2^28.
 * @param win              Window size in [1, 8192].
 * @param stride           Window stride in [1, 8192].
 * @param dilation         Intra-window dilation in [1, min(win, 64)].
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnSlidingWindowGather(
    void* x, void* out, void* index,
    int64_t numSteps, int64_t channels,
    int64_t win, int64_t stride, int64_t dilation,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
