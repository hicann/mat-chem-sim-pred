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

namespace neighbor_v5 {

static __aicore__ __attribute__((always_inline)) inline void SwapPairIfGreater(
    float& d0, float& d1, int32_t& i0, int32_t& i1)
{
    if (d0 > d1 || (d0 == d1 && i0 > i1)) {
        float td = d0; d0 = d1; d1 = td;
        int32_t ti = i0; i0 = i1; i1 = ti;
    }
}

__aicore__ __attribute__((always_inline)) inline void SortClusterInPlace(
    __ubuf__ float* sd, __ubuf__ int32_t* si, int32_t L, int32_t R)
{
    int32_t len = R - L + 1;
    if (len == 2) {
        float d0 = sd[L], d1 = sd[L + 1];
        int32_t i0 = si[L], i1 = si[L + 1];
        SwapPairIfGreater(d0, d1, i0, i1);
        sd[L] = d0; sd[L + 1] = d1;
        si[L] = i0; si[L + 1] = i1;
        return;
    }
    if (len == 3) {
        float d0 = sd[L], d1 = sd[L + 1], d2 = sd[L + 2];
        int32_t i0 = si[L], i1 = si[L + 1], i2 = si[L + 2];
        SwapPairIfGreater(d0, d1, i0, i1);
        SwapPairIfGreater(d1, d2, i1, i2);
        SwapPairIfGreater(d0, d1, i0, i1);
        sd[L] = d0; sd[L + 1] = d1; sd[L + 2] = d2;
        si[L] = i0; si[L + 1] = i1; si[L + 2] = i2;
        return;
    }
    TinyInsertSortPairs(sd + L, si + L, len);
}

static __aicore__ __attribute__((always_inline)) inline void BreakTiesInitTables(
    uint32_t sdOff, uint32_t siOff, uint32_t gPadOff, uint32_t iotaOff,
    uint32_t keyOff, uint8_t sReps, int32_t stride)
{
    using namespace med128_ub;
    uint32_t gData = gPadOff + 256u;
    set_mask_norm();
    ResetMaskAll();
    vconv_s322f32(UbF32(iotaOff), UbI32(IDX_I32), 1, 1, 1, 8, 8);
    vconv_s322f32(UbF32(keyOff), UbI32(siOff), sReps, 1, 1, 8, 8);
    vector_dup(UbF32(gPadOff), -1.0f, 1, 1, 1, 8, 8);
    vadds(UbF32(gData), UbF32(sdOff), 0.0f, sReps, 1, 1, 8, 8);
    vector_dup(UbU32(SHIFTR1), 0xFFFFFFFFu, 3, 1, 1, 8, 8);
    vector_dup(UbF32(ZERO_V), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(UbU32(CMP2), (stride == 32) ? 0x00000001u : 0u, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(keyOff), UbF32(keyOff), -1.0f, sReps, 1, 1, 8, 8);
#pragma clang loop unroll(disable)
    for (int32_t r = 1; r < static_cast<int32_t>(sReps); ++r) {
        vadds(UbF32(iotaOff + static_cast<uint32_t>(r) * 256u), UbF32(iotaOff),
              static_cast<float>(r * 64), 1, 1, 1, 8, 8);
    }
    set_vector_mask(0ULL, 1ULL);
    vector_dup(UbU32(SHIFTR1), 0xFFFFFF80u, 1, 1, 1, 8, 8);
    vector_dup(UbU32(SHIFTR2), 0xFFFFFFC0u, 1, 1, 1, 8, 8);
    vector_dup(UbU32(SHIFTR4), 0xFFFFFFF0u, 1, 1, 1, 8, 8);
    ResetMaskAll();
    if (stride == 64 || stride == 128) {
        set_vector_mask(0ULL, (stride == 64) ? 0x5555555555555555ULL : 0x1111111111111111ULL);
        vector_dup(UbU32(CMP2), 1u, 1, 1, 1, 8, 8);
        ResetMaskAll();
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BreakTiesScanMax(
    uint32_t gData, uint32_t tData, int32_t sSlots, uint8_t sReps, int32_t stride)
{
    using namespace med128_ub;
    const uint32_t shOffs[3] = {SHIFTR1, SHIFTR2, SHIFTR4};
    const int32_t shAdds[3] = {7, 6, 4};
    for (int32_t st = 0; st < 3; ++st) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(sSlots + shAdds[st]));
        vreducev2(UbU32(tData), UbU32(gData - 32u), UbU32(shOffs[st]), 1, 1, 0, 8, 0);
        set_mask_norm();
        ResetMaskAll();
        pipe_barrier(PIPE_V);
        vmax(UbF32(gData), UbF32(gData), UbF32(tData), sReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vmax(UbF32(tData), UbF32(gData), UbF32(gData - 32u), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(gData), UbF32(tData), UbF32(tData - 64u), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t gFinal = gData;
    if (stride >= 64) {
        vmax(UbF32(tData), UbF32(gData), UbF32(gData - 128u), sReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        gFinal = tData;
    }
    if (stride == 128) {
        vmax(UbF32(gData), UbF32(tData), UbF32(tData - 256u), sReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        gFinal = gData;
    }
    return gFinal;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BreakTiesPropagateGroup(
    uint32_t sdOff, uint32_t gPadOff, uint32_t tPadOff, uint32_t iotaOff,
    int32_t sSlots, uint8_t sReps, uint8_t sMaskReps, int32_t stride)
{
    using namespace med128_ub;
    uint32_t gData = gPadOff + 256u;
    uint32_t tData = tPadOff + 256u;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(sSlots + 7));
    vreducev2(UbU32(tData), UbU32(gData - 32u), UbU32(SHIFTR1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8(CMP0), UbF32(sdOff), UbF32(tData), sReps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbF32(gPadOff), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(UbF32(tPadOff), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP0), UbU16(CMP0), UbU16(CMP2), sMaskReps, 1, 1, 1, 8, 8, 8);
    vector_dup(UbU32(CMP_PTR), CMP0, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(CMP_PTR));
    pipe_barrier(PIPE_V);
    vsel(UbF32(gData), UbF32(iotaOff), UbF32(ZERO_V), sReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    return BreakTiesScanMax(gData, tData, sSlots, sReps, stride);
}

template <int32_t FixedStride>
__aicore__ __attribute__((always_inline)) inline void BreakExactTiesPipeVImpl(
    uint32_t sdOff, uint32_t siOff,
    uint32_t gPadOff, uint32_t tPadOff,
    uint32_t iotaOff, uint32_t keyOff,
    uint32_t saOff, uint32_t sbOff,
    int32_t qCnt, int32_t dynStride)
{
    using namespace med128_ub;
    const int32_t stride = (FixedStride != 0) ? FixedStride : dynStride;
    int32_t sSlots = qCnt * stride;
    uint8_t sReps = static_cast<uint8_t>((sSlots + 63) >> 6);
    uint8_t sMaskReps = static_cast<uint8_t>(((sSlots >> 3) + 255) >> 8);
    if (sMaskReps == 0) sMaskReps = 1;
    BreakTiesInitTables(sdOff, siOff, gPadOff, iotaOff, keyOff, sReps, stride);
    uint32_t gFinal = BreakTiesPropagateGroup(sdOff, gPadOff, tPadOff, iotaOff, sSlots, sReps, sMaskReps, stride);
    vaxpy(UbF32(keyOff), UbF32(gFinal), -256.0f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(saOff), UbF32(keyOff), UbU32(siOff), qCnt * (stride >> 5));
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = saOff;
    if (stride == 64 || stride == 128) {
        MrgSortStride64Or128(saOff, sbOff, qCnt, stride);
        sortedOff = sbOff;
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(sSlots * 2));
    vreducev2(UbU32(siOff), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

__attribute__((noinline)) __aicore__ inline void BreakExactTiesPipeV(
    uint32_t sdOff, uint32_t siOff,
    uint32_t gPadOff, uint32_t tPadOff,
    uint32_t iotaOff, uint32_t keyOff,
    uint32_t saOff, uint32_t sbOff,
    int32_t qCnt, int32_t stride)
{
    BreakExactTiesPipeVImpl<0>(sdOff, siOff, gPadOff, tPadOff, iotaOff, keyOff, saOff, sbOff, qCnt, stride);
}

__aicore__ __attribute__((always_inline)) inline void BuildActiveRowTieMasks(
    const __ubuf__ uint32_t* rawTieRow, int32_t nWords, int32_t nPad, int32_t K,
    uint32_t activeTie[4], uint32_t expMask[4], int32_t& outExpCnt, int32_t& outHi)
{
    for (int32_t w = 0; w < nWords; ++w) activeTie[w] = rawTieRow[w];
    for (int32_t w = nWords; w < 4; ++w) activeTie[w] = 0u;
    activeTie[nWords - 1] &= 0x7FFFFFFFu;
    if (K < nPad) {
        int32_t km1 = K - 1;
        bool crossK = ((activeTie[km1 >> 5] >> (km1 & 31)) & 1u) != 0u;
        int32_t limitBit = km1;
        if (crossK) {
            int32_t k = km1;
            while (k < nPad - 1 && (((activeTie[k >> 5] >> (k & 31)) & 1u) != 0u)) ++k;
            limitBit = k;
        }
        for (int32_t w = 0; w < nWords; ++w) {
            int32_t wLo = w << 5;
            if (limitBit <= wLo) activeTie[w] = 0u;
            else if (limitBit < wLo + 32) activeTie[w] &= (1u << (limitBit - wLo)) - 1u;
        }
    }
    int32_t cnt = 0, hi = 0;
    uint32_t carry = 0u;
    for (int32_t w = 0; w < nWords; ++w) {
        uint32_t tw = activeTie[w];
        uint32_t ew = tw | (tw << 1) | carry;
        carry = (tw >> 31) & 1u;
        expMask[w] = ew;
        if (ew != 0u) {
            cnt += FastPop32(ew);
            hi = (w << 5) + FastMsb32(ew) + 1;
        }
    }
    for (int32_t w = nWords; w < 4; ++w) expMask[w] = 0u;
    outExpCnt = cnt;
    outHi = hi;
}

}  // namespace neighbor_v5
