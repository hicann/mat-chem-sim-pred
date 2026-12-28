/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_VEC_PATHS_H
#define KUNIT_SG_VEC_PATHS_H

#include "kunit_sg_types.h"

namespace sg_kunit {

#ifdef __DAV_C220_VEC__
__aicore__ static inline void ScaleOuterRows8(
    __ubuf__ float* dst, __ubuf__ float* uB, __ubuf__ float* uA,
    int32_t r0, int32_t nDim, uint8_t rep)
{
    for (int32_t dr = 0; dr < 8; ++dr) {
        float scaleVal = uA[r0 + dr];
        vmuls(dst + dr * nDim, uB, scaleVal, rep, 1, 1, 8, 8);
    }
}

__aicore__ static inline void RunOuterK1Vec(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t tid = (static_cast<int32_t>(get_block_idx()) << 1) + static_cast<int32_t>(get_subblockid());
    const int32_t nT = static_cast<int32_t>(get_block_num()) << 1;
    const int32_t m8 = cfg.m >> 3;
    const int32_t q8 = SafeDiv32(m8, nT);
    const int32_t r8 = m8 - q8 * nT;
    const int32_t rBeg = (tid * q8 + ((tid < r8) ? tid : r8)) << 3;
    const int32_t rows = (q8 + ((tid < r8) ? 1 : 0)) << 3;
    if (rows <= 0) {
        return;
    }
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC) + static_cast<int64_t>(rBeg) * cfg.n;
    __ubuf__ float* uB = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* uA = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uOut[2] = {
        reinterpret_cast<__ubuf__ float*>(8192ULL), reinterpret_cast<__ubuf__ float*>(40960ULL)
    };

    copy_gm_to_ubuf(uB, gmB, 0, 1, static_cast<uint16_t>(cfg.n >> 3), 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    copy_gm_to_ubuf(uA, gmA + rBeg, 0, 1, static_cast<uint16_t>(rows >> 3), 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    const uint8_t rep = static_cast<uint8_t>(cfg.n >> 6);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
    int32_t chunkIdx = 0;
    for (int32_t r0 = 0; r0 < rows; r0 += 8, ++chunkIdx) {
        const int32_t s = chunkIdx & 1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
        ScaleOuterRows8(uOut[s], uB, uA, r0, cfg.n, rep);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(s);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(s);
        copy_ubuf_to_gm(gmC + static_cast<int64_t>(r0) * cfg.n, uOut[s], 0, 1, static_cast<uint16_t>(cfg.n), 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
}

__aicore__ static inline float ComputeFallbackDot(
    __gm__ float* pA, __gm__ float* pB,
    int32_t mId, int32_t nId, const SgKernelCfg& cfg, bool tA, bool tB)
{
    float acc = 0.0f;
    for (int32_t k = 0; k < cfg.k; ++k) {
        const int64_t aIdx = tA ? (static_cast<int64_t>(k) * cfg.m + mId)
                                : (static_cast<int64_t>(mId) * cfg.k + k);
        const int64_t bIdx = tB ? (static_cast<int64_t>(nId) * cfg.k + k)
                                : (static_cast<int64_t>(k) * cfg.n + nId);
        acc += pA[aIdx] * pB[bIdx];
    }
    return acc;
}

__aicore__ static inline void RunUniversalFallbackVec(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t aivId = (static_cast<int32_t>(get_block_idx()) << 1) + static_cast<int32_t>(get_subblockid());
    const int32_t totAiv = static_cast<int32_t>(get_block_num()) << 1;
    if (cfg.m <= 0 || cfg.n <= 0 || totAiv <= 0) {
        return;
    }
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    __ubuf__ float* uElem = reinterpret_cast<__ubuf__ float*>(0ULL);
    const int64_t totalOut = static_cast<int64_t>(cfg.batch) * cfg.m * cfg.n;
    for (int64_t idx = aivId; idx < totalOut; idx += totAiv) {
        const int32_t nId = static_cast<int32_t>(SafeMod64(idx, cfg.n));
        const int64_t rem = SafeDiv64(idx, cfg.n);
        const int32_t mId = static_cast<int32_t>(SafeMod64(rem, cfg.m));
        const int32_t bId = static_cast<int32_t>(SafeDiv64(rem, cfg.m));
        __gm__ float* pA = gmA + static_cast<int64_t>(bId) * cfg.m * cfg.k;
        __gm__ float* pB = gmB + static_cast<int64_t>(bId) * cfg.k * cfg.n;
        uElem[0] = ComputeFallbackDot(pA, pB, mId, nId, cfg, tA, tB);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        copy_ubuf_to_gm_align_b32(gmC + idx, uElem, 0, 1, 4U, 0, 0, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
#endif

}

#endif
