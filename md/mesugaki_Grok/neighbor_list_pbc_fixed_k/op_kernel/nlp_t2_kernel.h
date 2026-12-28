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

static __aicore__ __attribute__((always_inline)) inline void T2InitWsLayout(
    GM_ADDR extWsGm, const int32_t ns[3], int32_t cellStride,
    int32_t N, int32_t cores, int32_t coresPad, T2WsLayout& ws)
{
    int64_t sortedCap = (static_cast<int64_t>(N) + static_cast<int64_t>(cores) * 8LL + 7LL) & ~7LL;
    int64_t sortedArrBytes = sortedCap * 4LL;
    int64_t cellArrBytes = ((static_cast<int64_t>(ns[0]) * ns[1] * cellStride * 4LL) + 31LL) & ~31LL;
    int64_t flagsBytes = static_cast<int64_t>(cores) * 32LL;
    int64_t pencilLenBytes = ((static_cast<int64_t>(ns[0]) * ns[1] * 4LL) + 31LL) & ~31LL;
    int64_t c2Bytes = static_cast<int64_t>(cores) * coresPad * 4LL;
    int64_t tmpCap = (static_cast<int64_t>(N) + static_cast<int64_t>(cores) * cores * 8LL + 7LL) & ~7LL;
    int64_t tmpArrBytes = tmpCap * 4LL;
    ws.compactBase = extWsGm;
    ws.offSortedX = 0LL;
    ws.offSortedY = ws.offSortedX + sortedArrBytes;
    ws.offSortedZ = ws.offSortedY + sortedArrBytes;
    ws.offSortedId = ws.offSortedZ + sortedArrBytes;
    ws.offCellStart = ws.offSortedId + sortedArrBytes;
    ws.offCellCnt = ws.offCellStart + cellArrBytes;
    ws.offFlags = ws.offCellCnt + cellArrBytes;
    ws.offPencilLen = ws.offFlags + flagsBytes;
    ws.buildBase = extWsGm + ws.offPencilLen + pencilLenBytes;
    ws.offTmpX = 0LL;
    ws.offTmpY = ws.offTmpX + tmpArrBytes;
    ws.offTmpZ = ws.offTmpY + tmpArrBytes;
    ws.offTmpId = ws.offTmpZ + tmpArrBytes;
    ws.offTmpCid = ws.offTmpId + tmpArrBytes;
    ws.offChunkCnt = ws.offTmpCid + tmpArrBytes;
    ws.offChunkOff = ws.offChunkCnt + c2Bytes;
}

static __aicore__ __attribute__((always_inline)) inline void T2BuildFastLoopArgs(
    const T2StageParams& sp, GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    int32_t cStart, int32_t cEnd, int32_t balC0, int32_t balC1, float rc,
    bool balPencils, bool cyclicPencils, bool fastShiftEligible, bool vecPackK, S2LoopArgs& la)
{
    int32_t n0 = sp.ns[0], n1 = sp.ns[1], n2 = sp.ns[2];
    la.posGm = posGm; la.idxGm = idxGm; la.distGm = distGm; la.numGm = numGm;
    la.posBatchByte = posBatchByte; la.idxBatchByte = idxBatchByte;
    la.distBatchByte = distBatchByte; la.numBatchByte = numBatchByte;
    la.n0 = n0; la.n1 = n1; la.n2 = n2;
    la.dxLim = n0 < 3 ? n0 : 3; la.dyLim = n1 < 3 ? n1 : 3;
    la.cellStride = sp.cellStride; la.cores = sp.cores; la.K = sp.K;
    la.scanStart = balPencils ? balC0 : (cyclicPencils ? sp.cid * n2 : cStart);
    la.scanEnd = balPencils ? balC1 : (cyclicPencils ? n0 * n1 * n2 : cEnd);
    la.cyclicPencils = cyclicPencils ? 1 : 0;
    la.fastShiftEligible = fastShiftEligible ? 1 : 0;
    la.vecPackK = vecPackK ? 1 : 0;
    la.rc = rc;
}

static __aicore__ __attribute__((always_inline)) inline void T2RunStage2Dispatch(
    FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws, const T2StageParams& sp,
    GM_ADDR posGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t posBatchByte, int64_t idxBatchByte, int64_t distBatchByte, int64_t numBatchByte,
    int32_t a0, int32_t a1, int32_t cStart, int32_t cEnd, float rc,
    bool cellOrderFast, bool vecPackK, bool padCellArr)
{
    const int32_t* ns = sp.ns;
    int32_t numPencilsAll = ns[0] * ns[1];
    bool balPencils = cellOrderFast && padCellArr && bs.byPencil && (numPencilsAll <= 2304);
    bool cyclicPencils = (!balPencils) && cellOrderFast && bs.byPencil;
    bool fastShiftEligible = (sp.allInUnitBox != 0) && (ns[0] >= 5 && ns[1] >= 5 && ns[2] >= 5);
    int32_t balC0 = 0, balC1 = 0;
    Stage2InitTables(ws, sp, balPencils ? 1 : 0, cellOrderFast ? 1 : 0, balC0, balC1);
    if (cellOrderFast) {
        S2LoopArgs la;
        T2BuildFastLoopArgs(sp, posGm, idxGm, distGm, numGm,
                            posBatchByte, idxBatchByte, distBatchByte, numBatchByte,
                            cStart, cEnd, balC0, balC1, rc, balPencils, cyclicPencils,
                            fastShiftEligible, vecPackK, la);
        Stage2FastCellLoop(fb, bs, ws, la);
        return;
    }
    Stage2AtomOrderFallback(fb, ws, posGm, idxGm, distGm, numGm,
                            posBatchByte, idxBatchByte, distBatchByte, numBatchByte,
                            ns, sp.cellStride, a0, a1, sp.K, fastShiftEligible);
}

static __aicore__ __attribute__((always_inline)) inline void T2RunSingleBatch(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm, GM_ADDR extWsGm,
    int32_t b, int32_t N, int32_t K, float rc, int32_t cid, int32_t cores, int32_t coresPad,
    int32_t a0, int32_t a1, bool cellOrderFast, bool vecPackK)
{
    int64_t posBatchByte = static_cast<int64_t>(b) * N * 12LL;
    int64_t idxBatchByte = static_cast<int64_t>(b) * N * K * 4LL;
    int64_t distBatchByte = static_cast<int64_t>(b) * N * K * 4LL;
    int64_t numBatchByte = static_cast<int64_t>(b) * N * 4LL;
    constexpr uint32_t UB_BOX = 0x0000u;
    CopyGmToUbBytes(boxGm, static_cast<int64_t>(b) * 36LL, UB_BOX, 36u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    FastBox fb;
    InitFastBox(fb, UbF32(UB_BOX), rc);
    int32_t ns[3];
    ComputeGridDims(fb, N, ns);
    int32_t mMax = N / 2;
    if (mMax > MAX_CELLS) mMax = MAX_CELLS;
    if (mMax < 64) mMax = 64;
    int32_t nzPad = (ns[2] + 7) & ~7;
    bool padCellArr = (ns[2] <= 256) && (ns[0] * ns[1] >= cores) &&
        (static_cast<int64_t>(ns[0]) * ns[1] * nzPad <= static_cast<int64_t>(mMax) * 3LL);
    int32_t cellStride = padCellArr ? nzPad : ns[2];
    BucketScheme bs;
    InitBucketScheme(bs, ns[0], ns[1], ns[2], cores, padCellArr);
    int32_t cStart = 0, cEnd = 0;
    BucketCellRange(bs, cid, cStart, cEnd);
    T2WsLayout ws;
    T2InitWsLayout(extWsGm, ns, cellStride, N, cores, coresPad, ws);
    T2StageParams sp = {
        {ns[0], ns[1], ns[2]}, cid, cores, coresPad, N, K, a0, a1 - a0,
        cStart, cEnd - cStart, cellStride, padCellArr ? 1 : 0, 1, 0, 0, 0, 0, 0
    };
    Stage1AExecute(fb, bs, ws, posGm, posBatchByte, sp);
    PipeBarrier<PIPE_ALL>(); SyncAll(); set_mask_norm(); ResetMaskAll();
    Stage1BExecute(ws, sp);
    PipeBarrier<PIPE_ALL>(); SyncAll(); set_mask_norm(); ResetMaskAll();
    T2RunStage2Dispatch(fb, bs, ws, sp, posGm, idxGm, distGm, numGm,
                        posBatchByte, idxBatchByte, distBatchByte, numBatchByte,
                        a0, a1, cStart, cEnd, rc, cellOrderFast, vecPackK, padCellArr);
}

__aicore__ inline void neighbor_cell_list_kernel_impl(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    GM_ADDR extWsGm, int32_t B, int32_t N, int32_t K, float rc)
{
    set_atomic_none();
    int32_t cid = GetBlockIdx();
    int32_t cores = GetBlockNum();
    const int32_t safeCores = (cores > 0) ? cores : 1;
    int32_t coresPad = (cores + 7) & ~7;
    bool cellOrderFast = ((K & 7) == 0);
    bool vecPackK = (K == 8 || K == 16 || K == 32 || K == 64 || K == 128);
    InitCommonUbTables();
    int32_t totalUnits8 = (N + 7) >> 3;
    int32_t a0 = static_cast<int32_t>((static_cast<int64_t>(cid) * totalUnits8) / safeCores) << 3;
    int32_t a1 = static_cast<int32_t>((static_cast<int64_t>(cid + 1) * totalUnits8) / safeCores) << 3;
    if (a0 > N) a0 = N;
    if (a1 > N) a1 = N;
    for (int32_t b = 0; b < B; ++b) {
        T2RunSingleBatch(posGm, boxGm, idxGm, distGm, numGm, extWsGm,
                         b, N, K, rc, cid, cores, coresPad, a0, a1, cellOrderFast, vecPackK);
        if (b + 1 < B) {
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            set_mask_norm();
            ResetMaskAll();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace neighbor_v5
