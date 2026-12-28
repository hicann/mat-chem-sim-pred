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
 * Direct-launch C ABI for variable-length sequence bucket packing and mask generation.
 *
 * @param seqs             Device pointer to concatenated input sequences [sumLen, C] (FP32 or FP16).
 * @param offsets          Device pointer to prefix-sum offsets [B + 1] (INT32).
 * @param packed           Device pointer to packed buckets [G, cap, C] (same dtype as seqs).
 * @param mask             Device pointer to valid-row mask [G, cap] (INT8).
 * @param inverse          Device pointer to per-sequence start row index [B] (INT32, -1 if excluded).
 * @param caps             Device pointer to per-bucket used lengths [G] (INT32).
 * @param batch            Number of sequences B in [0, 8192].
 * @param sumLen           Total input rows sumLen in [0, 4194304].
 * @param channels         Channel width C in [1, 256].
 * @param numBuckets       Non-empty bucket count G in [0, 16].
 * @param cap              Maximum bucket capacity cap >= 0.
 * @param isFp16           false for FP32, true for FP16.
 * @param boundaries       Host pointer to strictly ascending bucket upper bounds [boundariesLen].
 * @param boundariesLen    Number of boundaries K in [1, 16].
 * @param padValue         Fill value for unoccupied bucket rows.
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnBucketPackMask(
    void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps,
    int64_t batch, int64_t sumLen, int64_t channels, int64_t numBuckets, int64_t cap,
    bool isFp16, const int64_t* boundaries, int64_t boundariesLen, float padValue,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
