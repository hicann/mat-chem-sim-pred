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
 * Direct-launch C ABI for overlapping 1D time-series patch extraction with short-sequence padding.
 *
 * @param x                Device pointer to input sequences [B, C, L] (FP32).
 * @param z                Device pointer to extracted patches [B, C, P, D] (FP32, D=patchLen).
 * @param padMask          Device pointer to per-patch validity mask [B, C, P] (INT8: 1 valid, 0 padded).
 * @param batch            Batch size B in [1, 4096].
 * @param channels         Channel count C in [1, 64].
 * @param seqLen           Sequence length L in [1, 4096].
 * @param patchLen         Patch length D in [2, 512].
 * @param stride           Patch stride S in [1, patchLen].
 * @param pad              Padding mode when L < patchLen: "zero" (default) or "last".
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnPatchEmbedOverlap(
    void* x, void* z, void* padMask,
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, const char* pad,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
