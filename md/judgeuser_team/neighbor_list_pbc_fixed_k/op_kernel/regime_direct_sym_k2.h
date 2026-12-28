/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsDirectSym {

__aicore__ inline void SymInitPhase2MaskOffsets(uint64_t ubBase, uint32_t firstR, uint32_t N_sort)
{
    if (firstR == 0U) {
        return;
    }
    float negInf = -__builtin_inff();
    __ubuf__ uint64_t* pmo64 = UbPtr<uint64_t>(ubBase, P2_MASK_OFF);
    pmo64[0] = 0x0000000400000000ULL;
    pmo64[1] = (N_sort == 128U) ? 0x0000000C00000008ULL : 0ULL;
    pmo64[2] = 0ULL;
    pmo64[3] = 0ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    const uint8_t totReps = static_cast<uint8_t>((firstR * N_sort) >> 6U);
    vector_dup(UbPtr<float>(ubBase, P2_VALS), negInf, totReps, 1U, 1U, 8U, 8U);
    const int32_t rowBytes = (N_sort == 128U) ? 16 : 8;
    __ubuf__ int32_t* pmo = UbPtr<int32_t>(ubBase, P2_MASK_OFF);
    set_mask_count();
    set_vector_mask(0ULL, 8ULL);
    vadds(pmo + 8, pmo, rowBytes, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 16ULL);
    vadds(pmo + 16, pmo, rowBytes * 2, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 32ULL);
    vadds(pmo + 32, pmo, rowBytes * 4, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    vadds(pmo + 64, pmo, rowBytes * 8, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadds(pmo + 128, pmo, rowBytes * 16, 2U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadds(pmo + 256, pmo, rowBytes * 32, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
}

__aicore__ inline void SymPostAndWaitMailbox(
    uint64_t ubBase, __gm__ uint32_t* mboxGm, uint32_t coreId, uint32_t b,
    uint32_t Cb, uint32_t gen, uint32_t firstR, uint32_t N_sort)
{
    __ubuf__ volatile uint32_t* txPtr = reinterpret_cast<__ubuf__ volatile uint32_t*>(ubBase + MBOX_TX_OFF);
    #pragma unroll
    for (uint32_t i = 0U; i < 7U; ++i) { txPtr[i] = gen; }
    txPtr[7] = ~gen;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
    copy_ubuf_to_gm(mboxGm + static_cast<uint64_t>(coreId) * MBOX_STRIDE_U32,
                    UbPtr<uint32_t>(ubBase, MBOX_TX_OFF), 0, 1U, 1U, 0U, 0U);
    SymInitPhase2MaskOffsets(ubBase, firstR, N_sort);

    __gm__ uint32_t* batchMboxBase = mboxGm + static_cast<uint64_t>(b * Cb) * MBOX_STRIDE_U32;
    __ubuf__ uint32_t* rxUbuf = UbPtr<uint32_t>(ubBase, MBOX_RX_OFF);
    __ubuf__ volatile const uint32_t* rxVol =
        reinterpret_cast<__ubuf__ volatile const uint32_t*>(ubBase + MBOX_RX_OFF);
    uint32_t donePeers = 0U;
    uint32_t spin = 0U;
    #pragma unroll 1
    while (donePeers < Cb && ++spin < 4000000U) {
        if (spin > 1U) {
            volatile uint32_t pause = 0U;
            for (uint32_t w = 0U; w < 64U; ++w) { pause += w; }
            (void)pause;
        }
        copy_gm_to_ubuf(rxUbuf, batchMboxBase, 0, 1U, static_cast<uint16_t>(Cb), 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        donePeers = 0U;
        for (uint32_t p = 0U; p < Cb; ++p) {
            if (rxVol[p * MBOX_STRIDE_U32] != gen || rxVol[p * MBOX_STRIDE_U32 + 7U] != (~gen)) {
                break;
            }
            ++donePeers;
        }
    }
    if (firstR > 0U) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
}

__aicore__ inline uint32_t SymPhase2CountAndPackNum(
    uint64_t ubBase, uint32_t R, uint32_t N_sort, uint32_t Ku, uint8_t* rowCnt)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* m64 = UbPtr<uint64_t>(ubBase, P2_MASK);
    __ubuf__ uint64_t* pNum64 = UbPtr<uint64_t>(ubBase, H_OUT_NUM);
    uint32_t maxCnt = 0U, evenNum = 0U;
    for (uint32_t r = 0U; r < R; ++r) {
        const uint32_t c = (N_sort == 64U)
            ? static_cast<uint32_t>(bcnt1(m64[r]))
            : static_cast<uint32_t>(bcnt1(m64[2U * r]) + bcnt1(m64[2U * r + 1U]));
        rowCnt[r] = static_cast<uint8_t>(c);
        if (c > maxCnt) { maxCnt = c; }
        const uint32_t cl = (c < Ku) ? c : Ku;
        if ((r & 1U) == 0U) { evenNum = cl; }
        else { pNum64[r >> 1U] = static_cast<uint64_t>(evenNum) | (static_cast<uint64_t>(cl) << 32U); }
    }
    if ((R & 1U) != 0U) { pNum64[R >> 1U] = static_cast<uint64_t>(evenNum); }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    return maxCnt;
}

__aicore__ inline uint32_t SymPhase2LoadAndMask(
    uint64_t ubBase, __gm__ float* wsTileGm, uint32_t rCur, uint32_t rBeg, uint32_t R,
    uint32_t T, uint32_t N_sort, uint32_t Ku, uint8_t* rowCnt)
{
    float negInf = -__builtin_inff();
    const uint8_t totReps = static_cast<uint8_t>((R * N_sort) >> 6U);
    __ubuf__ float* pVals = UbPtr<float>(ubBase, P2_VALS);
    __ubuf__ float* pSorted32 = UbPtr<float>(ubBase, P2_SORTED32);
    if (rCur > rBeg) {
        vector_dup(pVals, negInf, totReps, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
    const uint32_t trBeg = rCur >> 3U;
    const uint32_t trCount = ((rCur + R + 7U) >> 3U) - trBeg;
    copy_gm_to_ubuf(pSorted32, wsTileGm + static_cast<uint64_t>(trBeg) * static_cast<uint64_t>(T) * 64ULL,
                    0, 1U, static_cast<uint16_t>(trCount * T * 8U), 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    set_mask_norm(); set_vector_mask(0ULL, 0xFFFFULL);
    __ubuf__ uint16_t* dstBase16 = UbPtr<uint16_t>(ubBase, P2_VALS);
    __ubuf__ uint16_t* srcBase16 = UbPtr<uint16_t>(ubBase, P2_SORTED32);
    for (uint32_t r = 0U; r < R; ++r) {
        const uint32_t gr = rCur + r;
        __ubuf__ uint16_t* src16 = srcBase16 + ((gr >> 3U) - trBeg) * T * 128U + (gr & 7U) * 16U;
        vor(dstBase16 + r * N_sort * 2U, src16, src16, static_cast<uint8_t>(T), 1U, 1U, 1U, 1U, 8U, 8U);
    }
    set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vcmpvs_gt(UbPtr<uint8_t>(ubBase, P2_MASK), pVals, negInf, totReps, 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); pipe_barrier(PIPE_V);
    vgather(UbPtr<uint32_t>(ubBase, P2_MASK32), UbPtr<uint32_t>(ubBase, P2_MASK_OFF),
            static_cast<uint32_t>(ubBase) + P2_MASK, 8U, static_cast<uint8_t>((R + 7U) >> 3U));
    pipe_barrier(PIPE_V);
    return SymPhase2CountAndPackNum(ubBase, R, N_sort, Ku, rowCnt);
}

__aicore__ inline void SymPhase2Sort32(
    uint64_t ubBase, uint32_t R, uint32_t Nu, uint32_t N_sort,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    float negInf = -__builtin_inff(), posInf = __builtin_inff(), negOne = -1.0f;
    const uint8_t rep32 = static_cast<uint8_t>((R * 32U + 63U) >> 6U);
    __ubuf__ float* pVals = UbPtr<float>(ubBase, P2_VALS);
    __ubuf__ float* pCVal = UbPtr<float>(ubBase, P2_CVAL);
    __ubuf__ uint32_t* pCIdx = UbPtr<uint32_t>(ubBase, P2_CIDX);
    __ubuf__ float* pSorted32 = UbPtr<float>(ubBase, P2_SORTED32);
    __ubuf__ float* pAllVal = UbPtr<float>(ubBase, P2_ALLVAL);
    __ubuf__ int32_t* pAllIdx = UbPtr<int32_t>(ubBase, P2_ALLIDX);
    __ubuf__ float* pOutVal = UbPtr<float>(ubBase, P2_OUTVAL);
    __ubuf__ int32_t* pOutIdx = UbPtr<int32_t>(ubBase, P2_OUTIDX);

    vector_dup(pCVal, negInf, rep32, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(pCIdx), static_cast<int32_t>(-1), rep32, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(Nu));
    for (uint32_t r = 0U; r < R; ++r) {
        __ubuf__ uint32_t* fm = UbPtr<uint32_t>(ubBase, P2_MASK32 + r * 32U);
        CompactB32(pCVal + r * 32U, pVals + r * N_sort, fm);
        CompactB32(pCIdx + r * 32U, UbPtr<void>(ubBase, H_IDX_RAMP), fm);
    }
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vbitsort(pSorted32, pCVal, pCIdx, static_cast<uint8_t>(R)); pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* pSortU = UbPtr<uint32_t>(ubBase, P2_SORTED32);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pAllVal), pSortU, pSortU, static_cast<uint16_t>(R), 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pAllIdx), pSortU, pSortU, static_cast<uint16_t>(R), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
    vmuls(pOutVal, pAllVal, negOne, static_cast<uint8_t>(R), 1U, 1U, 8U, 4U);
    vadds(pOutIdx, pAllIdx, static_cast<int32_t>(0), static_cast<uint8_t>(R), 1U, 1U, 8U, 4U);
    vector_dup(pOutVal + 32U, posInf, static_cast<uint8_t>(R), 1U, 1U, 8U, 8U);
    vector_dup(pOutIdx + 32U, static_cast<int32_t>(-1), static_cast<uint8_t>(R), 1U, 1U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    SymStoreK64Out(ubBase, pOutVal, pOutIdx, distGmRow, idxGmRow, numGmRow, R);
}

__aicore__ inline void SymRunPhase1And2(
    uint64_t ubBase, BoxMeta& meta, __gm__ uint32_t* mboxGm, __gm__ float* wsTileGm,
    __gm__ float* distGmB, __gm__ int32_t* idxGmB, __gm__ int32_t* numGmB,
    uint32_t coreId, uint32_t b, uint32_t safeCb, uint32_t localId,
    uint32_t Nu, uint32_t Ku, uint32_t Np, uint32_t T, uint32_t N_pad, uint32_t gen)
{
    TileRun allRuns[16];
    const uint32_t totalRuns = SymBuildTileRuns(T, safeCb, localId, allRuns);
    uint32_t rIdx = 0U, subOff = 0U;
    while (rIdx < totalRuns) {
        TileRun runs[16];
        uint32_t numRuns = 0U, tbLocal[32];
        const uint32_t chunkM = SymChunkSliceRuns(allRuns, totalRuns, rIdx, subOff, runs, numRuns);
        SymChunkExpandAndD2(ubBase, meta, T, N_pad, runs, numRuns, chunkM);
        const uint32_t totalSurv = SymChunkMaskCount(ubBase, meta, T, Np - Nu, runs, numRuns, chunkM, tbLocal);
        SymChunkEvalDS48(ubBase, meta, T, N_pad, runs, numRuns, chunkM, totalSurv, tbLocal);
        SymChunkWriteWs(ubBase, wsTileGm, T, runs, numRuns, chunkM, rIdx < totalRuns);
    }
    constexpr uint32_t R_SLAB_MAX = 36U;
    const uint32_t rBeg = (localId * Nu) / safeCb, rEnd = ((localId + 1U) * Nu) / safeCb;
    const uint32_t firstR = (rBeg < rEnd) ? (((rEnd - rBeg) < R_SLAB_MAX) ? (rEnd - rBeg) : R_SLAB_MAX) : 0U;
    SymPostAndWaitMailbox(ubBase, mboxGm, coreId, b, safeCb, gen, firstR, N_pad);
    for (uint32_t rCur = rBeg; rCur < rEnd; rCur += R_SLAB_MAX) {
        const uint32_t R = ((rEnd - rCur) < R_SLAB_MAX) ? (rEnd - rCur) : R_SLAB_MAX;
        uint8_t rowCnt[36];
        const uint32_t maxCnt = SymPhase2LoadAndMask(ubBase, wsTileGm, rCur, rBeg, R, T, N_pad, Ku, rowCnt);
        if (maxCnt <= 32U && Ku == 64U) {
            SymPhase2Sort32(ubBase, R, Nu, N_pad, distGmB + static_cast<uint64_t>(rCur) * 64ULL,
                            idxGmB + static_cast<uint64_t>(rCur) * 64ULL, numGmB + static_cast<uint64_t>(rCur));
        } else {
            const uint64_t sPack = static_cast<uint64_t>(R) | (static_cast<uint64_t>(Nu) << 8U)
                | (static_cast<uint64_t>(N_pad) << 16U) | (static_cast<uint64_t>(Ku) << 24U)
                | (static_cast<uint64_t>(maxCnt) << 40U);
            SymPhase2WideSortCold(ubBase, sPack, rowCnt, distGmB + static_cast<uint64_t>(rCur) * Ku,
                                  idxGmB + static_cast<uint64_t>(rCur) * Ku, numGmB + static_cast<uint64_t>(rCur));
        }
        if (rCur + R_SLAB_MAX < rEnd) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
        }
    }
}

} // namespace NsDirectSym

extern "C" __global__ __vector__ void neighbor_list_direct_sym_kernel(
    GM_ADDR posGmAddr, GM_ADDR boxGmAddr, GM_ADDR idxGmAddr, GM_ADDR distGmAddr, GM_ADDR numGmAddr,
    GM_ADDR wsGmAddr, int32_t B, int32_t N, int32_t K, int32_t coresPerBatch,
    float r_cut, float rc2h, float rc2l, uint32_t gen)
{
    using namespace NsDirectSym;
    (void)B;
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    const uint32_t coreId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t Nu = static_cast<uint32_t>(N), Ku = static_cast<uint32_t>(K);
    const uint32_t Np = (Nu + 7U) & ~7U, T = Np >> 3U, N_pad = (Np <= 64U) ? 64U : 128U;
    const uint8_t repN = static_cast<uint8_t>(N_pad >> 6U);
    const uint32_t Cb = static_cast<uint32_t>(coresPerBatch);
    const uint32_t safeCb = (Cb > 0U) ? Cb : 1U;
    const uint32_t b = coreId / safeCb, localId = coreId % safeCb;
    AscendC::LocalTensor<uint8_t> root(AscendC::TPosition::VECCALC, 0, UB_TOTAL_BYTES);
    const uint64_t ubBase = reinterpret_cast<uint64_t>(root.GetPhyAddr());
    LoadGmToUb(UbPtr<void>(ubBase, H_BOX),
               reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(boxGmAddr) + static_cast<uint64_t>(b) * 9ULL), 36U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    LoadGmToUb(UbPtr<void>(ubBase, H_POS_RAW),
               reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(posGmAddr) + static_cast<uint64_t>(b) * Nu * 3ULL), Nu * 12U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    SymInitConstTables(ubBase, Nu, N_pad, repN);
    BoxMeta meta;
    SymComputeBoxMeta(ubBase, rc2h, rc2l, meta);
    const uint64_t vm0 = (Nu >= 64U) ? ~0ULL : ((1ULL << Nu) - 1ULL);
    const uint64_t vm1 = (Nu <= 64U) ? 0ULL : ((Nu >= 128U) ? ~0ULL : ((1ULL << (Nu - 64U)) - 1ULL));
    SymReduceSpanAndFlags(ubBase, Nu, N_pad, repN, vm0, vm1, r_cut, meta);
    SymRunPhase1And2(ubBase, meta, reinterpret_cast<__gm__ uint32_t*>(wsGmAddr),
                     reinterpret_cast<__gm__ float*>(wsGmAddr + 2048ULL) + static_cast<uint64_t>(b) * static_cast<uint64_t>(T * T) * 64ULL,
                     reinterpret_cast<__gm__ float*>(distGmAddr) + static_cast<uint64_t>(b) * Nu * Ku,
                     reinterpret_cast<__gm__ int32_t*>(idxGmAddr) + static_cast<uint64_t>(b) * Nu * Ku,
                     reinterpret_cast<__gm__ int32_t*>(numGmAddr) + static_cast<uint64_t>(b) * Nu,
                     coreId, b, safeCb, localId, Nu, Ku, Np, T, N_pad, gen);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
}
