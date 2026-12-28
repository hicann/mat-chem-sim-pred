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
 * Direct-launch C ABI for strided 3D volumetric block extraction with crop/pad boundary semantics.
 *
 * @param x                Device pointer to input volume [B, D0, D1, D2] (FP32 or FP16).
 * @param starts           Device pointer to slice start indices [B, 3] (INT32, negative normalized once).
 * @param sizes            Device pointer to requested slice sizes [B, 3] (INT32).
 * @param steps            Device pointer to slice strides [B, 3] (INT32, non-zero, negative supported).
 * @param y                Device pointer to extracted block [B, S0, S1, S2] (same dtype as x).
 * @param batch            Batch size B in [1, 8].
 * @param d0, d1, d2       Input volume spatial dimensions in [1, 65536].
 * @param s0, s1, s2       Output block spatial dimensions in [0, 512].
 * @param isFp16           false for FP32, true for FP16.
 * @param mode             "pad" (or nullptr) or "crop".
 * @param padValue         Constant fill value for out-of-bounds positions in "pad" mode.
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnBodySliceExtract(
    void* x, void* starts, void* sizes, void* steps, void* y,
    int64_t batch, int64_t d0, int64_t d1, int64_t d2,
    int64_t s0, int64_t s1, int64_t s2,
    bool isFp16, const char* mode, float padValue,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
