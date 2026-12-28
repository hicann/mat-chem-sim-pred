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
 * Direct-launch C ABI for real spherical harmonics Y_lm (l = 0..lmax, Condon-Shortley phase excluded).
 *
 * @param direction        Device pointer to unit direction vectors [B, N, K, 3] (FP32).
 * @param ylm              Device pointer to output harmonics [B, N, K, (lmax + 1)^2] (FP32).
 * @param batchSize        Batch count B in [1, 1024].
 * @param numAtoms         Atoms per sample N in [1, 10000].
 * @param numNeighbors     Neighbors per atom K in [1, 128].
 * @param lmax             Maximum angular momentum degree lmax in [0, 4].
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on failure.
 */
int32_t aclnnSphericalHarmonicsYlm(
    void* direction, void* ylm,
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors,
    int64_t lmax, int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
