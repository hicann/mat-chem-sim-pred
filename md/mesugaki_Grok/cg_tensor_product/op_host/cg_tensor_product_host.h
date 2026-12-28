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
 * Direct-launch C ABI for multi-path Clebsch-Gordan equivariant tensor product contraction (FP32).
 *
 * @param a                Device pointer to left irreps [rows, 2*l1 + 1] (FP32).
 * @param b                Device pointer to right irreps [rows, 2*l2 + 1] (FP32).
 * @param w                Device pointer to path weights [P, 2*loMax + 1, 2*l1 + 1, 2*l2 + 1] (FP32).
 * @param path             Device pointer to path table [P, 4] (INT32: l_out, offset_a, offset_b, offset_out).
 * @param out              Device pointer to contracted output [rows, outWidth] (FP32).
 * @param rows             Total sample count B * N in [0, 0x7FFFFFF].
 * @param numPaths         Number of paths P in [0, 128].
 * @param l1               Left angular momentum order in [0, 3].
 * @param l2               Right angular momentum order in [0, 3].
 * @param wm               Weight m_out stride (2 * L_o + 1), odd integer in [1, 9].
 * @param outWidth         Total output width sum(2 * l_out + 1) in [0, 25].
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on failure.
 */
int32_t aclnnCgTensorProduct(
    void* a, void* b, void* w, void* path, void* out,
    int64_t rows, int64_t numPaths, int64_t l1, int64_t l2,
    int64_t wm, int64_t outWidth, int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
