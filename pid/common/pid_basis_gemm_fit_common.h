/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_FIT_COMMON_H_
#define PID_BASIS_GEMM_FIT_COMMON_H_

#include <cstdint>

namespace pid_basis_gemm {

struct PidBasisGemmFitTilingData {
    uint32_t batch;
    uint32_t candidates;
    uint32_t core_num;
    uint32_t reserved;
};

// On failure leave the output untouched. Callers requiring alignment must check the status.
inline bool TryAlignUp(uint64_t value, uint64_t align, uint64_t& aligned)
{
    // CWE-369 fix: guard against zero alignment divisor.
    if (align == 0U) {
        return false;
    }
    // CWE-190 fix: avoid uint64_t wraparound in (value + align - 1U).
    const uint64_t rem = value % align;
    const uint64_t pad = rem == 0U ? 0U : align - rem;
    if (value > UINT64_MAX - pad) {
        return false;
    }
    aligned = value + pad;
    return true;
}

// Preserve the original PR's fallback for existing callers.
inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    uint64_t aligned = value;
    return TryAlignUp(value, align, aligned) ? aligned : value;
}

inline uint32_t ComputeCoreNum(int64_t batch)
{
    if (batch <= 0) {
        return 1U;
    }
    constexpr uint64_t kMaxCoreNum = 24U;
    constexpr uint64_t kLoopsPerTaskUnit = 16U;
    // CWE-190 fix: avoid uint32_t truncation and addition wraparound before clamping.
    const uint64_t task_units = (static_cast<uint64_t>(batch - 1) / kLoopsPerTaskUnit) + 1U;
    return task_units > kMaxCoreNum ? static_cast<uint32_t>(kMaxCoreNum) : static_cast<uint32_t>(task_units);
}

inline uint64_t GetWorkspaceSize()
{
    return AlignUp(sizeof(PidBasisGemmFitTilingData), 32U);
}

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_FIT_COMMON_H_
