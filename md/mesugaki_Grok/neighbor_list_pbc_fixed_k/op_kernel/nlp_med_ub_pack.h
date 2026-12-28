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

namespace med_ub {
static constexpr uint32_t BOX = 0x0000u;
static constexpr uint32_t M0 = 0x0200u;
static constexpr uint32_t M1 = 0x0400u;
static constexpr uint32_t M2 = 0x0600u;
static constexpr uint32_t M_EVEN = 0x0800u;
static constexpr uint32_t M_ODD = 0x0A00u;
static constexpr uint32_t SHIFT1 = 0x0C00u;
static constexpr uint32_t CMP_PTR = 0x0D00u;
static constexpr uint32_t POSINF = 0x0E00u;
static constexpr uint32_t NEGINF = 0x0F00u;
static constexpr uint32_t PXH = 0x1000u;
static constexpr uint32_t PYH = 0x2000u;
static constexpr uint32_t PZH = 0x3000u;
static constexpr uint32_t UH0 = 0x4000u;
static constexpr uint32_t UH1 = 0x5000u;
static constexpr uint32_t UH2 = 0x6000u;
static constexpr uint32_t PXL = 0x7000u;
static constexpr uint32_t PYL = 0x8000u;
static constexpr uint32_t PZL = 0x9000u;
static constexpr uint32_t UL0 = 0xA000u;
static constexpr uint32_t UL1 = 0xB000u;
static constexpr uint32_t UL2 = 0xC000u;
static constexpr uint32_t IDX_I32 = 0xD000u;
static constexpr uint32_t NPXH = 0xE000u;
static constexpr uint32_t NPYH = 0xF000u;
static constexpr uint32_t NPZH = 0x10000u;
static constexpr uint32_t NUH0 = 0x11000u;
static constexpr uint32_t NUH1 = 0x12000u;
static constexpr uint32_t NUH2 = 0x13000u;
static constexpr uint32_t T0 = 0x14000u;
static constexpr uint32_t T1 = 0x15000u;
static constexpr uint32_t T2 = 0x16000u;
static constexpr uint32_t T3 = 0x17000u;
static constexpr uint32_t T4 = 0x18000u;
static constexpr uint32_t T5 = 0x19000u;
static constexpr uint32_t T6 = 0x1A000u;
static constexpr uint32_t T7 = 0x1B000u;
static constexpr uint32_t T8 = 0x1C000u;
static constexpr uint32_t T9 = 0x1D000u;
static constexpr uint32_t T10 = 0x1E000u;
static constexpr uint32_t T11 = 0x1F000u;
static constexpr uint32_t CMP0 = 0x20000u;
static constexpr uint32_t CMP1 = 0x20100u;
static constexpr uint32_t CMP2 = 0x20200u;
static constexpr uint32_t NEG1 = 0x20300u;
static constexpr uint32_t CMP_SURV = 0x20400u;
static constexpr uint32_t CMP_HALF = 0x20800u;
static constexpr uint32_t CMP_NOTSELF = 0x20C00u;
static constexpr uint32_t S_D2 = 0x21000u;
static constexpr uint32_t S_IDX = 0x22000u;
static constexpr uint32_t S_I = 0x23000u;
static constexpr uint32_t S_K0 = 0x24000u;
static constexpr uint32_t S_K1 = 0x25000u;
static constexpr uint32_t S_K2 = 0x26000u;
static constexpr uint32_t SORT_A = 0x27000u;
static constexpr uint32_t RAW_POS = 0x27000u;
static constexpr uint32_t SORT_B = 0x29000u;
static constexpr uint32_t OUT_IDX = 0x2B000u;
static constexpr uint32_t OUT_DIST = 0x2D000u;
static constexpr uint32_t OUT_NUM = 0x2F000u;
static_assert(OUT_NUM + 2048u <= MAX_UB_BYTES, "Medium UB overflow");
static_assert(UL2 + 4096u <= 65536u, "vgather source UB must be < 64 KiB");
}  // namespace med_ub

static __aicore__ __attribute__((always_inline)) inline void PackBatchedK64(
    uint32_t outIdxOff, uint32_t outDistOff,
    uint32_t srcIdxOff, uint32_t srcDistOff,
    int32_t cnt, int32_t srcStride, uint8_t sBlk)
{
    if (srcStride == 32) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 8, 4);
        vector_dup(UbI32(outIdxOff + 128u), -1, static_cast<uint8_t>(cnt), 1, 1, 8, 8);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 8, 4);
        vector_dup(UbF32(outDistOff + 128u), PosInfF(), static_cast<uint8_t>(cnt), 1, 1, 8, 8);
        ResetMaskAll();
        return;
    }
    ResetMaskAll();
    vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 8, sBlk);
    vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 8, sBlk);
}

static __aicore__ __attribute__((always_inline)) inline void PackBatchedK128(
    uint32_t outIdxOff, uint32_t outDistOff,
    uint32_t srcIdxOff, uint32_t srcDistOff,
    int32_t cnt, int32_t srcStride)
{
    ResetMaskAll();
    if (srcStride == 128) {
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt * 2), 1, 1, 8, 8);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt * 2), 1, 1, 8, 8);
        return;
    }
    if (srcStride == 32) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 16, 4);
        vector_dup(UbI32(outIdxOff + 128u), -1, static_cast<uint8_t>(cnt), 1, 1, 16, 8);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 16, 4);
        vector_dup(UbF32(outDistOff + 128u), PosInfF(), static_cast<uint8_t>(cnt), 1, 1, 16, 8);
        ResetMaskAll();
        vector_dup(UbI32(outIdxOff + 256u), -1, static_cast<uint8_t>(cnt), 1, 1, 16, 8);
        vector_dup(UbF32(outDistOff + 256u), PosInfF(), static_cast<uint8_t>(cnt), 1, 1, 16, 8);
        return;
    }
    vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 16, 8);
    vector_dup(UbI32(outIdxOff + 256u), -1, static_cast<uint8_t>(cnt), 1, 1, 16, 8);
    vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 16, 8);
    vector_dup(UbF32(outDistOff + 256u), PosInfF(), static_cast<uint8_t>(cnt), 1, 1, 16, 8);
}

__attribute__((noinline)) __aicore__ inline void PackBatchedStrideToK(
    uint32_t outIdxOff, uint32_t outDistOff,
    uint32_t srcIdxOff, uint32_t srcDistOff,
    int32_t cnt, int32_t K, int32_t srcStride)
{
    uint8_t sBlk = static_cast<uint8_t>(srcStride >> 3);
    set_mask_norm();
    if (K == 8 || K == 16) {
        set_vector_mask(0ULL, K == 8 ? 0xFFULL : 0xFFFFULL);
        uint8_t dBlk = (K == 8) ? 1 : 2;
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, dBlk, sBlk);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, dBlk, sBlk);
        ResetMaskAll();
    } else if (K == 32) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 4, sBlk);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 4, sBlk);
        ResetMaskAll();
    } else if (K == 64) {
        PackBatchedK64(outIdxOff, outDistOff, srcIdxOff, srcDistOff, cnt, srcStride, sBlk);
    } else if (K == 128) {
        PackBatchedK128(outIdxOff, outDistOff, srcIdxOff, srcDistOff, cnt, srcStride);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void PackBatchedStrideToKInline(
    uint32_t outIdxOff, uint32_t outDistOff,
    uint32_t srcIdxOff, uint32_t srcDistOff,
    int32_t cnt, int32_t K, int32_t srcStride)
{
    if (K != 32 && K != 64) {
        PackBatchedStrideToK(outIdxOff, outDistOff, srcIdxOff, srcDistOff, cnt, K, srcStride);
        return;
    }
    uint8_t sBlk = static_cast<uint8_t>(srcStride >> 3);
    set_mask_norm();
    if (K == 64) {
        PackBatchedK64(outIdxOff, outDistOff, srcIdxOff, srcDistOff, cnt, srcStride, sBlk);
    } else {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(outIdxOff), UbI32(srcIdxOff), 0, static_cast<uint8_t>(cnt), 1, 1, 4, sBlk);
        vadds(UbF32(outDistOff), UbF32(srcDistOff), 0.0f, static_cast<uint8_t>(cnt), 1, 1, 4, sBlk);
        ResetMaskAll();
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void PackBatched32ToK(
    uint32_t outIdxOff, uint32_t outDistOff,
    uint32_t srcIdxOff, uint32_t srcDistOff,
    int32_t cnt, int32_t K)
{
    PackBatchedStrideToK(outIdxOff, outDistOff, srcIdxOff, srcDistOff, cnt, K, 32);
}

__aicore__ __attribute__((always_inline)) inline void WriteRowNoVS(
    __ubuf__ float* dstDist, __ubuf__ int32_t* dstIdx,
    uint32_t srcDistOff, uint32_t srcIdxOff,
    int32_t take, int32_t K)
{
    bool aligned32 = ((reinterpret_cast<uint64_t>(dstDist) | reinterpret_cast<uint64_t>(dstIdx)) & 31ULL) == 0ULL;
    if (aligned32) {
        WriteRowAlignedVec(dstDist, dstIdx, srcDistOff, srcIdxOff, take, K, true);
    } else {
        WriteRowUnalignedScalar(dstDist, dstIdx, srcDistOff, srcIdxOff, take, K, true);
    }
}

static __aicore__ __attribute__((always_inline)) inline void MrgSortStride64Or128(
    uint32_t saOff, uint32_t sbOff, int32_t cnt, int32_t stride)
{
    if (stride == 64) {
        for (int32_t s = 0; s < cnt; ++s) {
            uint32_t off = static_cast<uint32_t>(s) * 512u;
            __ubuf__ float* addr[4] = {
                UbF32(saOff + off), UbF32(saOff + off + 256u),
                UbF32(saOff + off), UbF32(saOff + off)
            };
            vmrgsort4(UbF32(sbOff + off), addr, 32ULL | (32ULL << 16), 1ULL | (0x3ULL << 8));
        }
    } else if (stride == 128) {
        __ubuf__ float* addr[4] = {
            UbF32(saOff), UbF32(saOff + 256u),
            UbF32(saOff + 512u), UbF32(saOff + 768u)
        };
        uint64_t src1 = 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48);
        vmrgsort4(UbF32(sbOff), addr, src1, static_cast<uint64_t>(cnt) | (0xFULL << 8));
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MedBuildNotSelfMasks(
    int32_t curI, int32_t qb, int32_t N, int32_t nPad)
{
    using namespace med_ub;
    int32_t wordsPerRow64 = nPad >> 6;
    int32_t fullW = N >> 6;
    uint64_t tailW = ((N & 63) == 0) ? 0ULL : ((1ULL << (N & 63)) - 1ULL);
    for (int32_t q = 0; q < qb; ++q) {
        int32_t ai = curI + q;
        __ubuf__ uint64_t* pNS = UbU64(CMP_NOTSELF + static_cast<uint32_t>(q) * 128u);
        for (int32_t w = 0; w < fullW; ++w) pNS[w] = 0xFFFFFFFFFFFFFFFFULL;
        if (fullW < wordsPerRow64) pNS[fullW] = tailW;
        for (int32_t w = fullW + 1; w < wordsPerRow64; ++w) pNS[w] = 0ULL;
        pNS[ai >> 6] &= ~(1ULL << (ai & 63));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void MedEmitPackedStrip(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t baseAtom, int32_t cnt, int32_t stride,
    bool vecPackK, const int32_t* takeArr, int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    if (vecPackK) {
        int32_t packed = 0;
        while (packed < cnt) {
            int64_t nextG = static_cast<int64_t>(b) * N + baseAtom + packed;
            if (bufCnt == maxOutAtoms) {
                FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM, K, bufBaseG, bufCnt, nextG);
            }
            int32_t batch = cnt - packed;
            if (batch > maxOutAtoms - bufCnt) batch = maxOutAtoms - bufCnt;
            uint32_t dst = static_cast<uint32_t>(bufCnt * K) * 4u;
            uint32_t src = static_cast<uint32_t>(packed * stride) * 4u;
            PackBatchedStrideToK(OUT_IDX + dst, OUT_DIST + dst, T1 + src, T0 + src, batch, K, stride);
            for (int32_t s = 0; s < batch; ++s) UbI32(OUT_NUM)[bufCnt + s] = takeArr[packed + s];
            bufCnt += batch;
            packed += batch;
            if (bufCnt == maxOutAtoms) {
                FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM, K, bufBaseG, bufCnt, nextG + batch);
            }
        }
        return;
    }
    const __ubuf__ float* sd = UbF32(T0);
    const __ubuf__ int32_t* si = UbI32(T1);
    float pinf = PosInfF();
    for (int32_t s = 0; s < cnt; ++s) {
        int32_t take = takeArr[s];
        __ubuf__ int32_t* oi = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* od = UbF32(OUT_DIST) + bufCnt * K;
        for (int32_t k = 0; k < take; ++k) { oi[k] = si[s * stride + k]; od[k] = sd[s * stride + k]; }
        for (int32_t k = take; k < K; ++k) { oi[k] = -1; od[k] = pinf; }
        UbI32(OUT_NUM)[bufCnt] = take;
        ++bufCnt;
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM, K, bufBaseG, bufCnt,
                          static_cast<int64_t>(b) * N + baseAtom + s + 1);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void MedUnpackAndDetectTies(
    uint32_t sortedOff, int32_t slots, uint8_t reps)
{
    using namespace med_ub;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(slots * 2));
    vreducev2(UbU32(T0), UbU32(sortedOff), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(T1), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(T0), UbF32(T0), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP1), UbF32(T0), 3.4e38f, reps, 1, 1, 8, 8);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(slots));
    vreducev2(UbU32(T2), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(T2), UbF32(T2), UbF32(T0), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_le(UbU8(CMP0), UbF32(T2), 0.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline bool MedFixBatchLargeTiesRow(
    const __ubuf__ float* sd, __ubuf__ int32_t* si,
    const __ubuf__ uint32_t* tieRow, int32_t vCnt, int32_t take)
{
    bool modified = false;
    int32_t pos = 0;
    while (pos + 1 < vCnt && pos < take) {
        int32_t w = pos >> 5;
        uint32_t mask = tieRow[w] & (0xFFFFFFFFu << (pos & 31));
        if (mask == 0u) { pos = (w + 1) << 5; continue; }
        int32_t start = (w << 5) + __builtin_ctz(mask);
        if (start + 1 >= vCnt || start >= take) break;
        int32_t end = start + 1;
        float d = sd[start];
        while (end < vCnt && sd[end] == d) ++end;
        if (end - start > 1) {
            modified = true;
            InsertSortRangeI32(si, start, end);
        }
        pos = end;
    }
    return modified;
}

static __aicore__ __attribute__((always_inline)) inline void MedTricBatchLoadAndSortChunk(
    int32_t subStart, int32_t c, int32_t cnt, int32_t stride, int32_t words, uint8_t reps,
    const int32_t mSurvArr[64], const int32_t flatOff[64])
{
    using namespace med_ub;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbF32(T0), NegInfF(), reps, 1, 1, 8, 8);
    vector_dup(UbI32(T1), -1, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    for (int32_t s = 0; s < cnt; ++s) {
        int32_t row = subStart + c + s;
        int32_t mS = mSurvArr[row];
        if (mS <= 0) continue;
        uint32_t src = static_cast<uint32_t>(flatOff[row]) * 4u;
        uint32_t dst = static_cast<uint32_t>(s * stride) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(mS));
        vadds(UbF32(T0 + dst), UbF32(S_D2 + src), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(T1 + dst), UbI32(S_K0 + src), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_A), UbF32(T0), UbU32(T1), cnt * words);
    pipe_barrier(PIPE_V);
    MrgSortStride64Or128(SORT_A, SORT_B, cnt, stride);
    MedUnpackAndDetectTies(SORT_B, cnt * stride, reps);
}

__attribute__((noinline)) __aicore__ inline void MedTricBatchLargeSurv(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iBase, int32_t subStart, int32_t subCnt,
    const int32_t mSurvArr[64], const int32_t flatOff[64], int32_t maxSurv, bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    int32_t stride = maxSurv <= 64 ? 64 : 128;
    int32_t chunkMax = 1024 / stride;
    int32_t words = stride >> 5;
    for (int32_t c = 0; c < subCnt; c += chunkMax) {
        int32_t cnt = subCnt - c;
        if (cnt > chunkMax) cnt = chunkMax;
        uint8_t reps = static_cast<uint8_t>((cnt * stride) >> 6);
        MedTricBatchLoadAndSortChunk(subStart, c, cnt, stride, words, reps, mSurvArr, flatOff);
        int32_t takeArr[16];
        bool modified = false;
        for (int32_t s = 0; s < cnt; ++s) {
            int32_t vCnt = 0;
            for (int32_t w = 0; w < words; ++w) vCnt += __builtin_popcount(UbU32(CMP1)[s * words + w]);
            takeArr[s] = vCnt < K ? vCnt : K;
            if (MedFixBatchLargeTiesRow(UbF32(T0) + s * stride, UbI32(T1) + s * stride,
                                        UbU32(CMP0) + s * words, vCnt, takeArr[s])) {
                modified = true;
            }
        }
        if (modified) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
        MedEmitPackedStrip(idxGm, distGm, numGm, b, N, K, iBase + subStart + c, cnt, stride,
                           vecPackK, takeArr, maxOutAtoms, bufBaseG, bufCnt);
    }
    set_mask_norm();
    ResetMaskAll();
}

static __aicore__ __attribute__((always_inline)) inline int32_t MedTricLargeSurvOneRow(
    const RefineLayout& rl, int32_t mS, uint32_t sOff, int32_t K,
    __ubuf__ float* oD, __ubuf__ int32_t* oI)
{
    using namespace med_ub;
    if (mS <= 0) {
        FillEmptyRowFast(oD, oI, K);
        return 0;
    }
    uint8_t sReps = static_cast<uint8_t>((mS + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vcmpvs_gt(UbU8(CMP0), UbF32(S_D2 + sOff), -3.4e38f, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mS));
    vreducev2(UbU32(T6), UbU32(S_D2 + sOff), UbU32(CMP0), 1, 1, 0, 8, 0);
    vreducev2(UbU32(T7), UbU32(S_K0 + sOff), UbU32(CMP0), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t vCnt = static_cast<int32_t>(get_rsvd_cnt());
    if (vCnt <= 0) {
        FillEmptyRowFast(oD, oI, K);
        return 0;
    }
    uint32_t sortedOff = HardwareSortPairs(T6, T7, SORT_A, SORT_B, vCnt);
    return UnpackExactD32TopK(rl, sortedOff, vCnt, K, oD, oI, true);
}

__attribute__((noinline)) __aicore__ inline void MedTricLargeSurv(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iBase, int32_t subStart, int32_t subCnt,
    const int32_t mSurvArr[64], const int32_t flatOff[64],
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    RefineLayout rl = {
        S_D2, S_IDX, PXH, PYH, PZH, S_K0, S_K1, S_K2,
        T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11,
        SORT_A, SORT_B, M_EVEN, M_ODD, CMP0, CMP1
    };
    for (int32_t s = 0; s < subCnt; ++s) {
        int32_t ai = iBase + subStart + s;
        __ubuf__ int32_t* oI = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* oD = UbF32(OUT_DIST) + bufCnt * K;
        uint32_t sOff = static_cast<uint32_t>(flatOff[subStart + s]) * 4u;
        int32_t take = MedTricLargeSurvOneRow(rl, mSurvArr[subStart + s], sOff, K, oD, oI);
        UbI32(OUT_NUM)[bufCnt] = take;
        ++bufCnt;
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + ai + 1);
        }
    }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5
