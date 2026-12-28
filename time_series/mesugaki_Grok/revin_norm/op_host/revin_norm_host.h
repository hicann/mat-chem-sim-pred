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
 * Direct-launch C ABI for Reversible Instance Normalization (RevIN) along the time axis.
 *
 * @param x                Device pointer to input tensor [B, L, C] (FP32, NaN-aware).
 * @param gamma            Optional device pointer to affine scale [C] (FP32, required when affine=true).
 * @param beta             Optional device pointer to affine shift [C] (FP32, required when affine=true).
 * @param y                Device pointer to normalized output [B, L, C] (FP32).
 * @param mean             Device pointer to exported time-axis mean [B, C] (FP32).
 * @param stdOut           Device pointer to exported population std [B, C] (FP32).
 * @param batch            Batch size B in [1, 8192].
 * @param seqLen           Sequence length L in [1, 4096].
 * @param channels         Channel count C in [1, 64].
 * @param eps              Non-negative numerical stability epsilon (default 1e-5).
 * @param affine           Whether to apply per-channel affine transform y * gamma + beta.
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnRevInNorm(
    void* x, void* gamma, void* beta,
    void* y, void* mean, void* stdOut,
    int64_t batch, int64_t seqLen, int64_t channels,
    float eps, bool affine,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
