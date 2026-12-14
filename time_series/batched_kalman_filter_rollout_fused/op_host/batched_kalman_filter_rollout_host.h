/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BATCHED_KALMAN_FILTER_ROLLOUT_HOST_H
#define BATCHED_KALMAN_FILTER_ROLLOUT_HOST_H

#include <cstdint>

/**
 * Experimental host launch shim for batched linear Kalman filter rollout.
 * Enforces Dx in [1,4], Dz in [1,2], Du in [0,2], positive B/T within int32,
 * and non-null control pointers when Du>0.
 * Does not verify device allocation size, dtype, or layout.
 */
extern "C" int32_t aclnnBatchedKalmanFilterRollout(
    void* z, void* u, void* x0, void* P0,
    void* FMat, void* BMat, void* HMat, void* QMat, void* RMat,
    void* xOut, void* POut,
    int64_t batch_size, int64_t seq_len,
    int64_t d_x, int64_t d_z, int64_t d_u,
    void* stream);

#endif  // BATCHED_KALMAN_FILTER_ROLLOUT_HOST_H