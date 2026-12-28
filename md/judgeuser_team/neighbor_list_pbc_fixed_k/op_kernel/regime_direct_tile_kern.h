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

namespace NsDirectTile {

__aicore__ inline bool TileResolveAssign(
    uint32_t cid, uint32_t B, uint32_t N, uint32_t nb,
    uint32_t& bBegin, uint32_t& bEnd, uint32_t& bStep, int32_t& fixedRowStart, int32_t& fixedRowCount)
{
    if (nb < B) {
        bBegin = cid; bEnd = B; bStep = nb;
        fixedRowStart = 0; fixedRowCount = static_cast<int32_t>(N);
        return true;
    }
    const uint32_t safeB = (B > 0U) ? B : 1U;
    uint32_t q = nb / safeB, rem = nb % safeB, qp1 = q + 1U;
    uint32_t safeQp1 = (qp1 > 0U) ? qp1 : 1U, safeQ = (q > 0U) ? q : 1U;
    uint32_t split = rem * safeQp1;
    uint32_t b = 0U, localCid = 0U, localCores = 1U;
    if (cid < split) {
        b = cid / safeQp1; localCid = cid % safeQp1; localCores = safeQp1;
    } else {
        b = rem + (cid - split) / safeQ; localCid = (cid - split) % safeQ; localCores = safeQ;
    }
    uint32_t safeLocalCores = (localCores > 0U) ? localCores : 1U;
    uint32_t rBase = N / safeLocalCores, rRem = N % safeLocalCores;
    fixedRowStart = static_cast<int32_t>(localCid * rBase + (localCid < rRem ? localCid : rRem));
    fixedRowCount = static_cast<int32_t>(rBase + (localCid < rRem ? 1U : 0U));
    if (fixedRowCount <= 0) { return false; }
    bBegin = b; bEnd = b + 1U; bStep = 1U;
    return true;
}

__aicore__ inline void TileInitSlab(
    uint64_t ubBase, const BoxMeta& meta, int32_t N_pad, int32_t tStart, int32_t fixedRowStart,
    int32_t T, uint32_t K_ub, uint32_t brcbBase, uint8_t brcbReps, bool batchSkipFast, bool& outBusy, bool& outInited)
{
    if (outBusy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); outBusy = false; }
    if (tStart > fixedRowStart) {
        for (int a = 0; a < 3; ++a) {
            __ubuf__ float* pPwhA = UbPtr<float>(ubBase, OFF_PWH) + a * N_pad;
            vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_PWH + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
                  reinterpret_cast<__ubuf__ uint32_t*>(pPwhA + brcbBase), 1U, 8U, brcbReps);
            if (!meta.noWrap) {
                __ubuf__ float* pWA = UbPtr<float>(ubBase, OFF_W) + a * N_pad;
                vbrcb(UbPtr<uint32_t>(ubBase, OFF_BRCB_W + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
                      reinterpret_cast<__ubuf__ uint32_t*>(pWA + brcbBase), 1U, 8U, brcbReps);
            }
        }
        pipe_barrier(PIPE_V);
    }
    vector_dup(UbPtr<int32_t>(ubBase, OFF_OUT_NUM), static_cast<int32_t>(0), 1U, 1U, 1U, 8U, 8U);
    outInited = false;
    if (batchSkipFast || K_ub > static_cast<uint32_t>(N_pad)) {
        const uint8_t repOut = static_cast<uint8_t>((static_cast<uint32_t>(T) * K_ub + 63U) >> 6U);
        vector_dup(UbPtr<int32_t>(ubBase, OFF_OUT_IDX), static_cast<int32_t>(-1), repOut, 1U, 1U, 8U, 8U);
        vector_dup(UbPtr<float>(ubBase, OFF_OUT_DIST), __builtin_inff(), repOut, 1U, 1U, 8U, 8U);
        outInited = true;
    }
}

__aicore__ inline void TileRunSlabChunks(
    const AscendC::LocalTensor<uint8_t>& root, uint64_t ubBase, BoxMeta& meta,
    int32_t Ni, int32_t N_pad, uint8_t repN, uint64_t vm0, uint64_t vm1,
    uint32_t K, uint32_t K_ub, uint32_t tieStride, int32_t tStart, int32_t T,
    uint32_t brcbBase, uint8_t brcbReps, bool checkKw, bool& batchSkipFast, bool& outInited)
{
    DsQueue dq;
    dq.nDS = 0; dq.totalDS = 0U; dq.brcbBase = brcbBase; dq.brcbReps = brcbReps;
    for (int32_t cOff = 0; cOff < T; ) {
        int32_t maxChunk = (!batchSkipFast && cOff == 0 && T > R_S1) ? 8 : R_S1;
        const int32_t R = ((T - cOff) < maxChunk) ? (T - cOff) : maxChunk;
        const uint32_t i0 = static_cast<uint32_t>(tStart + cOff);
        TileS1D2AndMask(ubBase, meta, N_pad, repN, vm0, vm1, R, i0, i0 - brcbBase, checkKw, batchSkipFast);
        uint8_t chunkDsTileR[R_S1], chunkDsM[R_S1];
        int32_t nChunkDs = 0;
        if (batchSkipFast) {
            nChunkDs = TileS1SkipFastCollect(ubBase, N_pad, T, cOff, R, K_ub, outInited, chunkDsTileR, chunkDsM);
        } else {
            TileS1FastSortAndExtract(ubBase, meta, N_pad, repN, cOff, R, K_ub, tieStride, checkKw);
            nChunkDs = TileS1CollectAndPrune(ubBase, meta, N_pad, repN, cOff, R, K, tieStride,
                                             batchSkipFast, chunkDsTileR, chunkDsM);
        }
        TileS1DispatchDS(root, ubBase, dq, meta, Ni, N_pad, K, K_ub, tStart,
                         chunkDsTileR, chunkDsM, nChunkDs, cOff + R >= T);
        cOff += R;
    }
}

__aicore__ inline void TileRunBatches(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t N, uint32_t K, float r_cut, uint32_t bBegin, uint32_t bEnd, uint32_t bStep,
    int32_t fixedRowStart, int32_t fixedRowCount)
{
    AscendC::LocalTensor<uint8_t> root(AscendC::TPosition::VECCALC, 0, TOTAL_UB_BYTES);
    const uint64_t ubBase = reinterpret_cast<uint64_t>(root.GetPhyAddr());
    const uint32_t K_ub = (K + 7U) & ~7U, tieStride = (K <= 64U) ? 64U : 128U;
    const int32_t Ni = static_cast<int32_t>(N), N_pad = (N <= 64U) ? 64 : 128;
    const uint8_t repN = static_cast<uint8_t>(N_pad >> 6);
    const int32_t T_TILE = (K_ub <= 64U) ? T_MAX : 20;
    float rch = 0.0f, rcl = 0.0f;
    SplitScalarF32(r_cut, rch, rcl);
    const float rc2_hi = r_cut * r_cut, rc2_lo = ((rch * rch - rc2_hi) + 2.0f * (rch * rcl)) + (rcl * rcl);
    const uint64_t vm0 = (N >= 64U) ? ~0ULL : ((1ULL << N) - 1ULL);
    const uint64_t vm1 = (N <= 64U) ? 0ULL : ((N >= 128U) ? ~0ULL : ((1ULL << (N - 64U)) - 1ULL));
    const int32_t firstT = (fixedRowCount < T_TILE) ? fixedRowCount : T_TILE;
    const uint32_t brcbBase0 = static_cast<uint32_t>(fixedRowStart) & ~7U;
    const uint8_t brcbReps0 = static_cast<uint8_t>(
        ((static_cast<uint32_t>(fixedRowStart) & 7U) + static_cast<uint32_t>(firstT) + 7U) >> 3U);
    bool firstBatch = true, outBusy = false;
    for (uint32_t b = bBegin; b < bEnd; b += bStep) {
        BoxMeta meta;
        meta.rc2_hi = rc2_hi; meta.rc2_lo = rc2_lo;
        PrepareBatch(ubBase, reinterpret_cast<__gm__ float*>(pos) + static_cast<uint64_t>(b) * N * 3U,
                     reinterpret_cast<__gm__ float*>(box) + static_cast<uint64_t>(b) * 9U,
                     Ni, N_pad, repN, vm1, brcbBase0, brcbReps0, r_cut, firstBatch, meta);
        firstBatch = false;
        bool batchSkipFast = meta.batchForceDS, checkKw = (!meta.noWrap) && (meta.maxB > 80.0f);
        for (int32_t tStart = fixedRowStart, rowEnd = fixedRowStart + fixedRowCount; tStart < rowEnd; tStart += T_TILE) {
            const int32_t T = ((rowEnd - tStart) < T_TILE) ? (rowEnd - tStart) : T_TILE;
            const uint32_t brcbBase = static_cast<uint32_t>(tStart) & ~7U;
            const uint8_t brcbReps = static_cast<uint8_t>(
                ((static_cast<uint32_t>(tStart) & 7U) + static_cast<uint32_t>(T) + 7U) >> 3U);
            bool outInited = false;
            TileInitSlab(ubBase, meta, N_pad, tStart, fixedRowStart, T, K_ub, brcbBase, brcbReps,
                         batchSkipFast, outBusy, outInited);
            TileRunSlabChunks(root, ubBase, meta, Ni, N_pad, repN, vm0, vm1, K, K_ub, tieStride,
                              tStart, T, brcbBase, brcbReps, checkKw, batchSkipFast, outInited);
            TileFlushSlabOut(ubBase, reinterpret_cast<__gm__ int32_t*>(idx) + static_cast<uint64_t>(b) * N * K,
                             reinterpret_cast<__gm__ float*>(dist) + static_cast<uint64_t>(b) * N * K,
                             reinterpret_cast<__gm__ int32_t*>(num) + static_cast<uint64_t>(b) * N,
                             tStart, T, K, K_ub, outBusy);
        }
    }
    if (outBusy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
}

} // namespace NsDirectTile

__global__ __vector__ __attribute__((aligned(512))) void neighbor_list_direct_tile_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint64_t packedNKBlk, float r_cut)
{
    AscendC::ICachePreLoad(int64_t(4));
    set_mask_norm();
    const uint32_t N = static_cast<uint32_t>(packedNKBlk & 0xFFFFULL);
    const uint32_t K = static_cast<uint32_t>((packedNKBlk >> 16U) & 0xFFFFULL);
    const uint32_t nb = static_cast<uint32_t>(packedNKBlk >> 32U);
    uint32_t bBegin = 0U, bEnd = 0U, bStep = 1U;
    int32_t fixedRowStart = 0, fixedRowCount = static_cast<int32_t>(N);
    if (!NsDirectTile::TileResolveAssign(static_cast<uint32_t>(get_block_idx()), B, N, nb,
                                         bBegin, bEnd, bStep, fixedRowStart, fixedRowCount)) {
        return;
    }
    NsDirectTile::TileRunBatches(pos, box, idx, dist, num, N, K, r_cut,
                                 bBegin, bEnd, bStep, fixedRowStart, fixedRowCount);
}
