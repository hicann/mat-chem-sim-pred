/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_SGEMM_FP16_CUBE_OP_HOST_SGEMM_FP16_CUBE_TILING_H
#define PDE_SGEMM_FP16_CUBE_OP_HOST_SGEMM_FP16_CUBE_TILING_H

#include <cstdint>

namespace sgemm_fp16_cube
{

constexpr int64_t kMaxBatch = 32;
constexpr int64_t kMaxDim = 4096;
constexpr int64_t kMaxOutElements = 1LL << 28;
constexpr int64_t kMaxTotalElements = 3LL << 28;
constexpr int64_t kMaxShift = 11;

struct SgemmFp16CubeTilingPlan
{
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t sA;
    uint32_t sB;
    uint32_t transA;
    uint32_t transB;
    uint32_t blockDim;
    uint32_t reserved;
};

inline uint32_t Align16(uint32_t v)
{
    return (v + 15U) & ~15U;
}

inline bool ValidateDims(int64_t b, int64_t m, int64_t n, int64_t k, int64_t sA, int64_t sB)
{
    if (b < 1 || b > kMaxBatch || m < 1 || m > kMaxDim || n < 1 || n > kMaxDim || k < 1 || k > kMaxDim)
    {
        return false;
    }
    if (sA < 0 || sA > kMaxShift || sB < 0 || sB > kMaxShift)
    {
        return false;
    }
    const int64_t mn = b * m * n;
    const int64_t mk = b * m * k;
    const int64_t kn = b * k * n;
    return (mn <= kMaxOutElements) && (mk + kn + mn <= kMaxTotalElements);
}

inline bool PlanSgemmFp16Cube(int64_t b, int64_t m, int64_t n, int64_t k, int64_t sA, int64_t sB, bool transA,
                              bool transB, SgemmFp16CubeTilingPlan* outPlan, uint64_t* outWorkspaceBytes)
{
    if (outPlan == nullptr || outWorkspaceBytes == nullptr)
    {
        return false;
    }
    if (!ValidateDims(b, m, n, k, sA, sB))
    {
        return false;
    }
    outPlan->batch = static_cast<uint32_t>(b);
    outPlan->m = static_cast<uint32_t>(m);
    outPlan->n = static_cast<uint32_t>(n);
    outPlan->k = static_cast<uint32_t>(k);
    outPlan->sA = static_cast<uint32_t>(sA);
    outPlan->sB = static_cast<uint32_t>(sB);
    outPlan->transA = transA ? 1U : 0U;
    outPlan->transB = transB ? 1U : 0U;
    outPlan->blockDim = 1U;
    outPlan->reserved = 0U;
    const uint64_t m16 = Align16(outPlan->m);
    const uint64_t n16 = Align16(outPlan->n);
    const uint64_t k16 = Align16(outPlan->k);
    const uint64_t aHalfBytes = static_cast<uint64_t>(outPlan->batch) * m16 * k16 * 2ULL;
    const uint64_t bHalfBytes = static_cast<uint64_t>(outPlan->batch) * n16 * k16 * 2ULL;
    const uint64_t rawBytes = 2ULL * aHalfBytes + 2ULL * bHalfBytes;
    *outWorkspaceBytes = ((rawBytes + 255ULL) / 256ULL) * 256ULL;
    return true;
}

}  // namespace sgemm_fp16_cube

#endif
