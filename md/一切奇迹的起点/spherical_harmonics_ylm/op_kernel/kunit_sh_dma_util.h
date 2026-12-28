/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_DMA_UTIL_H
#define QIJI_SH_DMA_UTIL_H

#include "kunit_sh_df_const.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

using namespace AscendC;

struct ShBlockRange {
    int64_t begin;
    int64_t end;
};

__aicore__ inline ShBlockRange ShCalcBlockRange(int64_t total, int64_t chunk) {
    int64_t bid = static_cast<int64_t>(GetBlockIdx());
    int64_t begin = bid * chunk;
    int64_t end0 = begin + chunk;
    int64_t end = (end0 < total) ? end0 : total;
    return {begin, end};
}

__aicore__ inline void ShSetMaskNorm(uint64_t highMask, uint64_t lowMask) {
    set_mask_norm();
    set_vector_mask(highMask, lowMask);
}

__aicore__ inline void ShInitVecState() {
    set_atomic_none();
    ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ inline uint64_t ShPack4U16(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return static_cast<uint64_t>(a)
        | (static_cast<uint64_t>(b) << 16)
        | (static_cast<uint64_t>(c) << 32)
        | (static_cast<uint64_t>(d) << 48);
}

__aicore__ inline void ShStoreVa16(__ubuf__ uint64_t* dst, const uint16_t v[16]) {
    dst[0] = ShPack4U16(v[0], v[1], v[2], v[3]);
    dst[1] = ShPack4U16(v[4], v[5], v[6], v[7]);
    dst[2] = ShPack4U16(v[8], v[9], v[10], v[11]);
    dst[3] = ShPack4U16(v[12], v[13], v[14], v[15]);
}

__aicore__ inline void ShDmaGm2UbAl32(__ubuf__ float* dst, __gm__ const float* src, int nF) {
    if ((nF & 7) == 0) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(dst),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)),
            0, 1, static_cast<uint16_t>(nF >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ void*>(dst),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)),
            0, 1, static_cast<uint32_t>(nF * 4), 0, 0, 0, 0);
    }
}

__aicore__ inline void ShDmaUb2Gm(__gm__ float* dst, __ubuf__ float* src, int nF) {
    if ((nF & 7) == 0) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void*>(dst),
            reinterpret_cast<__ubuf__ void*>(src),
            0, 1, static_cast<uint16_t>(nF >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ void*>(dst),
            reinterpret_cast<__ubuf__ void*>(src),
            0, 1, static_cast<uint32_t>(nF * 4), 0, 0, 0, 0);
    }
}

__aicore__ inline void ShDmaUb2GmBlk32(__gm__ float* dst, __ubuf__ float* src, uint16_t blkCnt) {
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ void*>(dst),
        reinterpret_cast<__ubuf__ void*>(src),
        0, 1, blkCnt, 0, 0);
}

__aicore__ inline void ShPadTailWithOnes(__ubuf__ float* dst, int nF, int gF) {
    float oneF = 1.0f;
    int tailF = gF - nF;
    int fullR = tailF >> 6;
    int remF = tailF & 63;
    if (fullR > 0) {
        vector_dup(dst + nF, oneF, static_cast<uint8_t>(fullR), 1, 1, 8, 8);
    }
    if (remF > 0) {
        ShSetMaskNorm(0ULL, (1ULL << remF) - 1ULL);
        vector_dup(dst + nF + (fullR << 6), oneF, 1, 1, 1, 8, 8);
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShLoadTileRaw(
    __ubuf__ float* dst, __gm__ const float* src, int raw, int gCount, event_t ev) {
    int nF = raw * 3;
    int gF = gCount * 3;
    if (nF < gF) {
        if ((nF & 7) == 0) {
            copy_gm_to_ubuf(
                reinterpret_cast<__ubuf__ void*>(dst),
                reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)),
                0, 1, static_cast<uint16_t>(nF >> 3), 0, 0);
            SetFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE2_V>(ev);
            ShPadTailWithOnes(dst, nF, gF);
            SetFlag<HardEvent::MTE2_V>(ev);
            return;
        }
        float oneF = 1.0f;
        int padR = (gF + 63) >> 6;
        vector_dup(dst, oneF, static_cast<uint8_t>(padR), 1, 1, 8, 8);
        SetFlag<HardEvent::V_MTE2>(ev);
        WaitFlag<HardEvent::V_MTE2>(ev);
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ void*>(dst),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)),
            0, 1, static_cast<uint32_t>(nF * 4), 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_V>(ev);
        return;
    }
    copy_gm_to_ubuf(
        reinterpret_cast<__ubuf__ void*>(dst),
        reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)),
        0, 1, static_cast<uint16_t>(nF >> 3), 0, 0);
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void ShBuildGatherIdx64(__ubuf__ uint32_t* pIdx, int raw) {
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(pIdx);
    p64[0] = (12ULL << 32) | 0ULL;
    p64[1] = (36ULL << 32) | 24ULL;
    p64[2] = (60ULL << 32) | 48ULL;
    p64[3] = (84ULL << 32) | 72ULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(pIdx);
    int32_t s96 = 96;
    int32_t s192 = 192;
    int32_t s384 = 384;
    vadds(pI + 8, pI, s96, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pI + 16, pI, s192, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pI + 32, pI, s384, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (raw < 64) {
        uint32_t zeroU = 0U;
        ShSetMaskNorm(0ULL, ~((1ULL << raw) - 1ULL));
        vector_dup(pIdx, zeroU, 1, 1, 1, 8, 8);
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void ShGatherXyzSoa(
    __ubuf__ float* pSoa, __ubuf__ uint32_t* pIdx, uint32_t inBaseB, int soaS) {
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 3 * soaS), pIdx, inBaseB + 0U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 1 * soaS), pIdx, inBaseB + 4U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 2 * soaS), pIdx, inBaseB + 8U, 8, 1);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShInitXyzReduceMasks(__ubuf__ uint64_t* pM) {
    pM[0] = 0x9249249249249249ULL;
    pM[4] = 0x4924924924924924ULL;
    pM[8] = 0x2492492492492492ULL;
}

__aicore__ inline void ShReduceDeinterleaveXyz(
    __ubuf__ float* pSoa, __ubuf__ float* pIn, __ubuf__ uint64_t* pM, int soaS) {
    __ubuf__ uint32_t* srcU = reinterpret_cast<__ubuf__ uint32_t*>(pIn);
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 3 * soaS),
        srcU, reinterpret_cast<__ubuf__ uint32_t*>(pM + 0), 1, 1, 0, 8, 0);
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 1 * soaS),
        srcU, reinterpret_cast<__ubuf__ uint32_t*>(pM + 8), 1, 1, 0, 8, 0);
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(pSoa + 2 * soaS),
        srcU, reinterpret_cast<__ubuf__ uint32_t*>(pM + 4), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShPackSoaToAos16(
    uint64_t soaB, uint64_t dstB, int soaS, int numCh, int n8) {
    uint64_t sP[16];
    uint64_t dP[16];
    for (int i = 0; i < 16; ++i) {
        int ch = (i < numCh) ? i : 0;
        sP[i] = soaB + static_cast<uint64_t>(ch * soaS * 4);
        dP[i] = dstB + static_cast<uint64_t>(i * 32);
    }
    uint8_t pReps = static_cast<uint8_t>(n8 >> 3);
    uint16_t pdSt = (pReps == 1) ? 0 : 16;
    uint16_t psSt = (pReps == 1) ? 0 : 1;
    set_va_reg_sb(VA0, dP);
    set_va_reg_sb(VA1, dP + 8);
    set_va_reg_sb(VA2, sP);
    set_va_reg_sb(VA3, sP + 8);
    scatter_vnchwconv_b32(VA0, VA2, pReps, pdSt, psSt);
}

#endif

}

#endif
