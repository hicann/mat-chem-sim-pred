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

#include "qsc_pct_2b_h32.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct PctLargeUb {
    static constexpr uint32_t CHUNK_R = 4096U;
    static constexpr uint32_t PROPA = 0x00000U;
    static constexpr uint32_t PROPB = 0x10300U;
    static constexpr uint32_t BUF0 = 0x10300U;
    static constexpr uint32_t BUF1 = 0x14400U;
    static constexpr uint32_t BUF2 = 0x18700U;
    static constexpr uint32_t RAW = 0x20400U;
    static constexpr uint32_t HIST = 0x24400U;
    static constexpr uint32_t HIST2 = 0x26400U;
    static constexpr uint32_t P2_IN0 = 0x00000U;
    static constexpr uint32_t P2_IN1 = 0x08400U;
    static constexpr uint32_t P2_W0 = 0x10700U;
    static constexpr uint32_t P2_W1 = 0x18800U;
    static constexpr uint32_t P2_OUT0 = 0x20B00U;
    static constexpr uint32_t P2_OUT1 = 0x22C00U;
    static constexpr uint32_t NMASK = 0x28400U;
    static constexpr uint32_t BMASK = 0x28C00U;
    static constexpr uint32_t CMASK = 0x29400U;
    static constexpr uint32_t BTREE = 0x29C00U;
    static constexpr uint32_t ZERO = 0x2A000U;
    static constexpr uint32_t ONE = 0x2A100U;
    static constexpr uint32_t RAD = 0x2A200U;
    static constexpr uint32_t INV = 0x2A300U;
    static constexpr uint32_t PRE = 0x2A400U;
    static constexpr uint32_t SCALE = 0x2A600U;
    static constexpr uint32_t ZPI = 0x2A700U;
    static constexpr uint32_t CMP = 0x2A800U;
    static constexpr uint32_t SIGNM = 0x2A900U;
    static constexpr uint32_t T0 = 0x2AC00U;
    static constexpr uint32_t T1 = 0x2AF00U;
    static constexpr uint32_t T2 = 0x2B000U;
    static constexpr uint32_t T3 = 0x2B300U;
};

QSC_INLINE const __ubuf__ float* QscPctLargeLoadRawChunk(
    const __gm__ float* xPtr, uint32_t r0, uint32_t nr, uint32_t C, uint32_t chAbs,
    uint32_t& stride, uint32_t& colOff)
{
    if (C == 1U) {
        CopyGmToUbContigF32(PctLargeUb::RAW, xPtr + r0, nr);
        stride = 1U;
        colOff = 0U;
    } else if (C <= 16U) {
        CopyGmToUbContigF32(PctLargeUb::RAW, xPtr + static_cast<uint64_t>(r0) * C, nr * C);
        stride = C;
        colOff = chAbs;
    } else {
        copy_gm_to_ubuf_align_b32(
            UbF32<PctLargeUb::RAW>(),
            const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(r0) * C + chAbs),
            0, static_cast<uint16_t>(nr), 4U, 0, 0, (C - 1U) << 2, 0);
        stride = 8U;
        colOff = 0U;
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return UbF32<PctLargeUb::RAW>();
}

QSC_INLINE void QscPctLargeLoadColSmallR(const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs)
{
    if (C == 1U) {
        CopyGmToUbContigF32(PctLargeUb::PROPA, xPtr + chAbs, R);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        return;
    }
    uint32_t stepR = (C > 0U && C <= 16U) ? (4096U / C) : 512U;
    __ubuf__ float* dp = UbF32<PctLargeUb::PROPA>();
    for (uint32_t r0 = 0U; r0 < R; r0 += stepR) {
        uint32_t nr = (R - r0 < stepR) ? (R - r0) : stepR;
        uint32_t stride = 1U;
        uint32_t colOff = 0U;
        const __ubuf__ float* rp = QscPctLargeLoadRawChunk(xPtr, r0, nr, C, chAbs, stride, colOff);
        for (uint32_t i = 0U; i < nr; ++i) {
            dp[r0 + i] = rp[i * stride + colOff];
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

QSC_INLINE void QscPctLargeSmallR(
    const __gm__ float* xPtr, QuantPctArgs args, uint32_t firstC, uint32_t width)
{
    uint32_t R = args.rows;
    uint32_t C = args.channels;
    uint8_t repsR = static_cast<uint8_t>((R + 63U) >> 6);
    __ubuf__ float* radP = UbF32<PctLargeUb::RAD>();
    for (uint32_t bi = 0U; bi < width; ++bi) {
        QscPctLargeLoadColSmallR(xPtr, R, C, firstC + bi);
        vcmpv_eq(UbU8<PctLargeUb::CMASK>(), UbF32<PctLargeUb::PROPA>(), UbF32<PctLargeUb::PROPA>(), repsR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(R));
        vreducev2(UbU32<PctLargeUb::PROPB>(), UbU32<PctLargeUb::PROPA>(), UbU32<PctLargeUb::CMASK>(), 1, 1, 0, 8, 0);
        set_mask_norm();
        SetFullMask();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
        if (cnt == 0U) { radP[bi] = -1.0f; continue; }
        if (cnt == 1U) {
            float v = UbF32<PctLargeUb::PROPB>()[0];
            radP[bi] = (v < 0.0f) ? -v : v;
            continue;
        }
        uint32_t sortedOff = SortDescInUB(PctLargeUb::PROPB, PctLargeUb::PROPA, PctLargeUb::PROPB, cnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint64_t p0b = 0ULL;
        uint64_t p1b = 0ULL;
        uint32_t k0 = 0U;
        uint32_t k1 = 0U;
        ComputePctPosF64Cold(cnt, args.qLoF64Bits, args.qHiF64Bits, p0b, p1b, k0, k1);
        uint32_t k0b = (k0 + 1U < cnt) ? (k0 + 1U) : k0;
        uint32_t k1b = (k1 + 1U < cnt) ? (k1 + 1U) : k1;
        const __ubuf__ float* sp = UbF32Dyn(sortedOff);
        radP[bi] = LerpPctRadiusF64Cold(sp[(cnt - 1U - k0) << 1], sp[(cnt - 1U - k0b) << 1],
                                        sp[(cnt - 1U - k1) << 1], sp[(cnt - 1U - k1b) << 1], p0b, p1b, k0, k1);
    }
}

QSC_INLINE void QscPctLargeAccumHistPass1(uint32_t nv)
{
    uint8_t vReps = static_cast<uint8_t>((nv + 63U) >> 6);
    vshr(UbI32<PctLargeUb::BUF2>(), UbI32<PctLargeUb::BUF0>(), 31, vReps, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vor(UbU16<PctLargeUb::BUF2>(), UbU16<PctLargeUb::BUF2>(), UbU16<PctLargeUb::SIGNM>(), vReps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vand(UbU16<PctLargeUb::BUF1>(), UbU16<PctLargeUb::BUF0>(), UbU16<PctLargeUb::BUF2>(), vReps, 1, 1, 1, 8, 8, 8);
    vor(UbU16<PctLargeUb::BUF0>(), UbU16<PctLargeUb::BUF0>(), UbU16<PctLargeUb::BUF2>(), vReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32<PctLargeUb::BUF0>(), UbI32<PctLargeUb::BUF0>(), UbI32<PctLargeUb::BUF1>(), vReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vshr(UbU32<PctLargeUb::BUF0>(), UbU32<PctLargeUb::BUF0>(), 21U, vReps, 1, 1, 8, 8, false);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint32_t* bp = UbU32<PctLargeUb::BUF0>();
    __ubuf__ uint32_t* hp = UbU32<PctLargeUb::HIST>();
    uint32_t i = 0U;
    for (; i + 4U <= nv; i += 4U) {
        hp[bp[i]] += 1U; hp[bp[i + 1U]] += 1U; hp[bp[i + 2U]] += 1U; hp[bp[i + 3U]] += 1U;
    }
    for (; i < nv; ++i) { hp[bp[i]] += 1U; }
}

QSC_INLINE uint32_t QscPctLargeHistPass1(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs, uint32_t stepR)
{
    vector_dup(UbU32<PctLargeUb::HIST>(), 0U, 32, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t totalValid = 0U;
    for (uint32_t r0 = 0U; r0 < R; r0 += stepR) {
        uint32_t nr = (R - r0 < stepR) ? (R - r0) : stepR;
        if (C == 1U) {
            CopyGmToUbContigF32(PctLargeUb::BUF1, xPtr + r0, nr);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            uint32_t stride = 1U;
            uint32_t colOff = 0U;
            const __ubuf__ float* rp = QscPctLargeLoadRawChunk(xPtr, r0, nr, C, chAbs, stride, colOff);
            __ubuf__ float* dp = UbF32<PctLargeUb::BUF1>();
            for (uint32_t i = 0U; i < nr; ++i) {
                dp[i] = rp[i * stride + colOff];
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        uint8_t cReps = static_cast<uint8_t>((nr + 63U) >> 6);
        vcmpv_eq(UbU8<PctLargeUb::CMASK>(), UbF32<PctLargeUb::BUF1>(), UbF32<PctLargeUb::BUF1>(), cReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(nr));
        vreducev2(UbU32<PctLargeUb::BUF0>(), UbU32<PctLargeUb::BUF1>(), UbU32<PctLargeUb::CMASK>(), 1, 1, 0, 8, 0);
        set_mask_norm();
        SetFullMask();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t nv = static_cast<uint32_t>(get_rsvd_cnt());
        if (nv == 0U) { continue; }
        totalValid += nv;
        QscPctLargeAccumHistPass1(nv);
    }
    return totalValid;
}

QSC_INLINE void QscPctLargeResolveSmallBkt(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs, uint32_t stepR,
    uint32_t u, uint32_t targetB, const uint32_t rankToU[4], const uint32_t rem1[4], float resolved[4])
{
    __ubuf__ float* colP = UbF32<PctLargeUb::PROPB>();
    uint32_t collected = 0U;
    for (uint32_t r0 = 0U; r0 < R; r0 += stepR) {
        uint32_t nr = (R - r0 < stepR) ? (R - r0) : stepR;
        uint32_t stride = 1U;
        uint32_t colOff = 0U;
        const __ubuf__ float* rp = QscPctLargeLoadRawChunk(xPtr, r0, nr, C, chAbs, stride, colOff);
        for (uint32_t i = 0U; i < nr; ++i) {
            float v = rp[i * stride + colOff];
            if (v == v && (FloatToOrdered(v) >> 21) == targetB) {
                colP[collected++] = v;
            }
        }
    }
    if (collected == 1U) {
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (rankToU[j] == u) { resolved[j] = colP[0]; }
        }
        return;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    uint32_t sortedOff = SortDescInUB(PctLargeUb::PROPB, PctLargeUb::PROPA, PctLargeUb::PROPB, collected);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ float* sp = UbF32Dyn(sortedOff);
    for (uint32_t j = 0U; j < 4U; ++j) {
        if (rankToU[j] == u) {
            resolved[j] = sp[(collected - 1U - rem1[j]) << 1];
        }
    }
}

QSC_INLINE void QscPctLargeCountFineHist(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs, uint32_t stepR,
    uint32_t histOff, uint8_t histReps, uint32_t prefShift, uint32_t targetPref,
    uint32_t binShift, uint32_t binMask)
{
    vector_dup(UbU32Dyn(histOff), 0U, histReps, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint32_t* h = UbU32Dyn(histOff);
    for (uint32_t r0 = 0U; r0 < R; r0 += stepR) {
        uint32_t nr = (R - r0 < stepR) ? (R - r0) : stepR;
        uint32_t stride = 1U;
        uint32_t colOff = 0U;
        const __ubuf__ float* rp = QscPctLargeLoadRawChunk(xPtr, r0, nr, C, chAbs, stride, colOff);
        for (uint32_t i = 0U; i < nr; ++i) {
            float v = rp[i * stride + colOff];
            if (v != v) { continue; }
            uint32_t k = FloatToOrdered(v);
            if ((k >> prefShift) == targetPref) {
                h[(k >> binShift) & binMask] += 1U;
            }
        }
    }
}

QSC_INLINE void QscPctLargeResolvePass3(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs, uint32_t stepR,
    uint32_t u, uint32_t j, uint32_t pref22, const uint32_t rankToU[4],
    const uint32_t bkt2[4], const uint32_t rem2[4], float resolved[4])
{
    QscPctLargeCountFineHist(xPtr, R, C, chAbs, stepR, PctLargeUb::HIST, 16, 10U, pref22, 0U, 1023U);
    const __ubuf__ uint32_t* h3 = UbU32<PctLargeUb::HIST>();
    uint32_t cum3 = 0U;
    for (uint32_t b = 0U; b < 1024U; ++b) {
        uint32_t cnt = h3[b];
        if (cnt == 0U) { continue; }
        for (uint32_t jj = j; jj < 4U; ++jj) {
            bool hit = (rankToU[jj] == u) && (bkt2[jj] == bkt2[j]) && (rem2[jj] >= cum3) && (rem2[jj] < cum3 + cnt);
            if (hit) {
                resolved[jj] = OrderedToFloat((pref22 << 10) | b);
            }
        }
        cum3 += cnt;
    }
}

QSC_INLINE bool QscPctLargeHasDupBkt2(
    uint32_t u, uint32_t j, const uint32_t rankToU[4],
    const uint32_t bkt2[4], const uint32_t rem2[4], float resolved[4])
{
    for (uint32_t k = 0U; k < j; ++k) {
        if (rankToU[k] == u && bkt2[k] == bkt2[j] && rem2[k] == rem2[j]) {
            resolved[j] = resolved[k];
            return true;
        }
    }
    return false;
}

QSC_INLINE void QscPctLargeResolveFineBkt(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t chAbs, uint32_t stepR,
    uint32_t u, uint32_t targetB, const uint32_t rankToU[4], const uint32_t rem1[4], float resolved[4])
{
    QscPctLargeCountFineHist(xPtr, R, C, chAbs, stepR, PctLargeUb::HIST2, 32, 21U, targetB, 10U, 2047U);
    const __ubuf__ uint32_t* h2 = UbU32<PctLargeUb::HIST2>();
    uint32_t bkt2[4] = {0, 0, 0, 0};
    uint32_t rem2[4] = {0, 0, 0, 0};
    uint32_t cum2 = 0U;
    for (uint32_t b = 0U; b < 2048U; ++b) {
        uint32_t cnt = h2[b];
        if (cnt == 0U) { continue; }
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (rankToU[j] == u && rem1[j] >= cum2 && rem1[j] < cum2 + cnt) {
                bkt2[j] = b; rem2[j] = rem1[j] - cum2;
            }
        }
        cum2 += cnt;
    }
    for (uint32_t j = 0U; j < 4U; ++j) {
        if (rankToU[j] != u || QscPctLargeHasDupBkt2(u, j, rankToU, bkt2, rem2, resolved)) {
            continue;
        }
        QscPctLargeResolvePass3(xPtr, R, C, chAbs, stepR, u, j, (targetB << 11) | bkt2[j], rankToU, bkt2, rem2, resolved);
    }
}

QSC_INLINE uint32_t QscPctLargeScanBkt1(
    const uint32_t rank[4], uint32_t rem1[4], uint32_t uBkt[4], uint32_t uCnt[4], uint32_t rankToU[4])
{
    uint32_t bkt1[4] = {0, 0, 0, 0};
    uint32_t bktCnt[4] = {0, 0, 0, 0};
    const __ubuf__ uint32_t* hp = UbU32<PctLargeUb::HIST>();
    uint32_t cum = 0U;
    for (uint32_t b = 0U; b < 2048U; ++b) {
        uint32_t cnt = hp[b];
        if (cnt == 0U) { continue; }
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (rank[j] >= cum && rank[j] < cum + cnt) {
                bkt1[j] = b; rem1[j] = rank[j] - cum; bktCnt[j] = cnt;
            }
        }
        cum += cnt;
    }
    uint32_t nUnique = 0U;
    for (uint32_t j = 0U; j < 4U; ++j) {
        uint32_t found = nUnique;
        for (uint32_t u = 0U; u < nUnique; ++u) {
            if (uBkt[u] == bkt1[j]) { found = u; break; }
        }
        if (found == nUnique) { uBkt[nUnique] = bkt1[j]; uCnt[nUnique] = bktCnt[j]; ++nUnique; }
        rankToU[j] = found;
    }
    return nUnique;
}

QSC_INLINE void QscPctLargeLargeR(
    const __gm__ float* xPtr, QuantPctArgs args, uint32_t firstC, uint32_t width)
{
    uint32_t R = args.rows;
    uint32_t C = args.channels;
    uint32_t stepR = (C == 1U) ? PctLargeUb::CHUNK_R : ((C <= 16U) ? (4096U / C) : 512U);
    stepR = (stepR > PctLargeUb::CHUNK_R) ? PctLargeUb::CHUNK_R : stepR;
    __ubuf__ float* radP = UbF32<PctLargeUb::RAD>();
    for (uint32_t bi = 0U; bi < width; ++bi) {
        uint32_t chAbs = firstC + bi;
        uint32_t totalValid = QscPctLargeHistPass1(xPtr, R, C, chAbs, stepR);
        if (totalValid == 0U) { radP[bi] = -1.0f; continue; }
        uint64_t p0b = 0ULL; uint64_t p1b = 0ULL;
        uint32_t k0 = 0U; uint32_t k1 = 0U;
        ComputePctPosF64Cold(totalValid, args.qLoF64Bits, args.qHiF64Bits, p0b, p1b, k0, k1);
        uint32_t rank[4] = {k0, (k0 + 1U < totalValid) ? (k0 + 1U) : k0, k1, (k1 + 1U < totalValid) ? (k1 + 1U) : k1};
        uint32_t rem1[4] = {0, 0, 0, 0}; uint32_t uBkt[4]; uint32_t uCnt[4]; uint32_t rankToU[4];
        uint32_t nUnique = QscPctLargeScanBkt1(rank, rem1, uBkt, uCnt, rankToU);
        float resolved[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t u = 0U; u < nUnique; ++u) {
            if (uCnt[u] <= 8192U) {
                QscPctLargeResolveSmallBkt(xPtr, R, C, chAbs, stepR, u, uBkt[u], rankToU, rem1, resolved);
            } else {
                QscPctLargeResolveFineBkt(xPtr, R, C, chAbs, stepR, u, uBkt[u], rankToU, rem1, resolved);
            }
        }
        radP[bi] = LerpPctRadiusF64Cold(resolved[0], resolved[1], resolved[2], resolved[3], p0b, p1b, k0, k1);
    }
}

QSC_INLINE void QscPctLargeProcessGroup(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qPtr,
    QuantPctArgs args, uint32_t firstC, uint32_t width)
{
    vector_dup(UbF32<PctLargeUb::RAD>(), -1.0f, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    if (args.rows <= 8192U) {
        QscPctLargeSmallR(xPtr, args, firstC, width);
    } else {
        QscPctLargeLargeR(xPtr, args, firstC, width);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    bool hasTiny = false;
    bool hasZero = false;
    CalibVecSymWithInv(PctLargeUb::RAD, PctLargeUb::SCALE, PctLargeUb::ZPI, PctLargeUb::INV, PctLargeUb::PRE,
                       PctLargeUb::T0, PctLargeUb::T1, PctLargeUb::T2, PctLargeUb::T3, PctLargeUb::ONE,
                       PctLargeUb::CMASK, PctLargeUb::CMP, width, 1U, 0U, args.invDenomHi, args.denomF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    CopyUbToGmContigB32(sPtr + firstC, PctLargeUb::SCALE, width);
    CopyUbToGmContigB32(zPtr + firstC, PctLargeUb::ZPI, width);
    SetCmpMaskAddr(PctLargeUb::CMP, PctLargeUb::NMASK);
    QscPass2Pitch64DbEncode(xPtr, qPtr, PctLargeUb::P2_IN0, PctLargeUb::P2_IN1, PctLargeUb::P2_W0,
                            PctLargeUb::P2_W1, PctLargeUb::P2_OUT0, PctLargeUb::P2_OUT1, PctLargeUb::NMASK,
                            PctLargeUb::BMASK, PctLargeUb::BTREE, PctLargeUb::ZERO, PctLargeUb::INV,
                            PctLargeUb::PRE, PctLargeUb::ZERO, PctLargeUb::ZPI, PctLargeUb::SCALE,
                            args.rows, args.channels, firstC, width, 2U, args.qmin, args.qmax,
                            args.qminF, args.qmaxF, true, hasTiny, hasZero);
}

QSC_INLINE void QuantPctLargeBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctArgs args)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t nCores = static_cast<uint32_t>(get_block_num());
    const uint32_t safeCores = (nCores > 0U) ? nCores : 1U;
    uint32_t baseG = args.numGroups / safeCores;
    uint32_t remG = args.numGroups - baseG * safeCores;
    uint32_t gStart = cid * baseG + ((cid < remG) ? cid : remG);
    uint32_t gCount = baseG + ((cid < remG) ? 1U : 0U);
    if (gCount == 0U) { return; }
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    SetFullMask();
    vector_dup(UbF32<PctLargeUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<PctLargeUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbU32<PctLargeUb::SIGNM>(), 0x80000000U, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (uint32_t gi = 0U; gi < gCount; ++gi) {
        uint32_t firstC = (gStart + gi) * args.tileC;
        uint32_t width = (args.channels - firstC < args.tileC) ? (args.channels - firstC) : args.tileC;
        QscPctLargeProcessGroup(xPtr, sPtr, zPtr, qPtr, args, firstC, width);
    }
}

}  // namespace QuantV4
#endif
