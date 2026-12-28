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
 * Direct-launch C ABI for FP32-emulated batched GEMM via Dekker 3x FP16 Cube matmuls.
 *
 * @param a                Device pointer to input A ([B, M, K] if !transposeA else [B, K, M], FP32).
 * @param b                Device pointer to input B ([B, K, N] if !transposeB else [B, N, K], FP32).
 * @param c                Device pointer to output C ([B, M, N], FP32).
 * @param batch            Batch count B in [1, 32].
 * @param m, n, k          Logical GEMM dimensions in [1, 4096].
 * @param scaleA, scaleB   Power-of-two prescaling exponents in [0, 11] (default 11).
 * @param transposeA       Whether physical A is transposed [B, K, M].
 * @param transposeB       Whether physical B is transposed [B, N, K].
 * @param availableCoreNum Available AI Core (Cube cluster) count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnSgemmFp16Cube(
    void* a, void* b, void* c,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t scaleA, int64_t scaleB,
    bool transposeA, bool transposeB,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
