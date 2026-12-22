/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Gated DeltaNet Matrix-Memory Recurrence Scan Fused Kernel (ICLR 2025).
 *
 * Stores per-head matrix memory S [D, D] in key-major transposed UB layout
 * S_by_k[j * D + i] = S[i, j] so recall (S @ k_t), rank-1 Householder/Delta
 * state update (alpha_t * S + u_t @ k_t^T), and readout (S @ q_t) execute as
 * 100% 32B-aligned SIMD Vector instructions across value dimension i = 0..D-1.
 */

#include "kernel_operator.h"
#include "../op_host/gated_deltanet_chunk_scan_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kMaxD = 64U;
constexpr uint32_t kMaxStateElems = kMaxD * kMaxD;
constexpr uint32_t kMaxTileL = 32U;
constexpr uint32_t kMaxTileVecElems = kMaxTileL * kMaxD;
constexpr uint32_t kWorkFloats = 512U;

class GatedDeltanetChunkScanKernel {
public:
    __aicore__ inline GatedDeltanetChunkScanKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR alpha, GM_ADDR beta, GM_ADDR initState,
        GM_ADDR out, GM_ADDR finalState,
        const GatedDeltanetChunkScanTiling& tiling)
    {
        batchSize_ = tiling.batch_size;
        numHeads_ = tiling.num_heads;
        seqLen_ = tiling.seq_len;
        headDim_ = tiling.head_dim;
        tileLen_ = (tiling.tile_len > 0U && tiling.tile_len <= kMaxTileL)
                       ? tiling.tile_len
                       : kMaxTileL;
        InitGlobalBuffers(q, k, v, alpha, beta, initState, out, finalState);
        InitPipeBuffers();
    }

    __aicore__ inline void Process()
    {
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        const uint32_t totalHeads = batchSize_ * numHeads_;
        for (uint32_t bh = block; bh < totalHeads; bh += blocks) {
            ProcessHead(bh);
        }
    }

private:
    __aicore__ inline void InitGlobalBuffers(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR alpha, GM_ADDR beta, GM_ADDR initState,
        GM_ADDR out, GM_ADDR finalState)
    {
        const uint64_t totalHeads = static_cast<uint64_t>(batchSize_) * numHeads_;
        const uint64_t totalSeq = totalHeads * seqLen_;
        const uint64_t totalVec = totalSeq * headDim_;
        const uint64_t totalState = totalHeads * headDim_ * headDim_;

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q), totalVec);
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k), totalVec);
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v), totalVec);
        alphaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), totalSeq);
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta), totalSeq);
        initStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initState), totalState);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), totalVec);
        finalStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(finalState), totalState);
    }

    __aicore__ inline void InitPipeBuffers()
    {
        pipe_.InitBuffer(stateColBuf_, kMaxStateElems * sizeof(float));
        pipe_.InitBuffer(stateRowBuf_, kMaxStateElems * sizeof(float));
        pipe_.InitBuffer(qTileBuf_, kMaxTileVecElems * sizeof(float));
        pipe_.InitBuffer(kTileBuf_, kMaxTileVecElems * sizeof(float));
        pipe_.InitBuffer(vTileBuf_, kMaxTileVecElems * sizeof(float));
        pipe_.InitBuffer(outTileBuf_, kMaxTileVecElems * sizeof(float));
        pipe_.InitBuffer(alphaTileBuf_, kMaxTileL * sizeof(float));
        pipe_.InitBuffer(betaTileBuf_, kMaxTileL * sizeof(float));
        pipe_.InitBuffer(vecWorkBuf_, kWorkFloats * sizeof(float));
    }

    __aicore__ inline void TransposeSquareInUb(
        const LocalTensor<float>& dst,
        const LocalTensor<float>& src, uint32_t dim)
    {
        for (uint32_t i = 0U; i < dim; ++i) {
            const uint32_t rowBase = i * dim;
            for (uint32_t j = 0U; j < dim; ++j) {
                dst.SetValue(j * dim + i, src.GetValue(rowBase + j));
            }
        }
    }

    __aicore__ inline void MatVecColMajor(
        const LocalTensor<float>& dst,
        const LocalTensor<float>& stateCol,
        const LocalTensor<float>& vecTile, uint32_t vecBase,
        const LocalTensor<float>& work, uint32_t dim)
    {
        LocalTensor<float> tmp0 = work[192];
        LocalTensor<float> tmp1 = work[256];
        LocalTensor<float> tmp2 = work[320];
        LocalTensor<float> tmp3 = work[384];
        Duplicate(dst, 0.0f, dim);
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0U; j < dim; j += 4U) {
            Muls(tmp0, stateCol[(j + 0U) * dim], vecTile.GetValue(vecBase + j + 0U), dim);
            Muls(tmp1, stateCol[(j + 1U) * dim], vecTile.GetValue(vecBase + j + 1U), dim);
            Muls(tmp2, stateCol[(j + 2U) * dim], vecTile.GetValue(vecBase + j + 2U), dim);
            Muls(tmp3, stateCol[(j + 3U) * dim], vecTile.GetValue(vecBase + j + 3U), dim);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp1, dim);
            Add(tmp2, tmp2, tmp3, dim);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp2, dim);
            PipeBarrier<PIPE_V>();
            Add(dst, dst, tmp0, dim);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void UpdateStateColMajor(
        const LocalTensor<float>& stateCol,
        const LocalTensor<float>& uVec,
        const LocalTensor<float>& kTile, uint32_t vecBase,
        float alphaVal, const LocalTensor<float>& work, uint32_t dim)
    {
        LocalTensor<float> tmp0 = work[192];
        LocalTensor<float> tmp1 = work[256];
        LocalTensor<float> tmp2 = work[320];
        LocalTensor<float> tmp3 = work[384];
        Muls(stateCol, stateCol, alphaVal, dim * dim);
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0U; j < dim; j += 4U) {
            Muls(tmp0, uVec, kTile.GetValue(vecBase + j + 0U), dim);
            Muls(tmp1, uVec, kTile.GetValue(vecBase + j + 1U), dim);
            Muls(tmp2, uVec, kTile.GetValue(vecBase + j + 2U), dim);
            Muls(tmp3, uVec, kTile.GetValue(vecBase + j + 3U), dim);
            PipeBarrier<PIPE_V>();
            Add(stateCol[(j + 0U) * dim], stateCol[(j + 0U) * dim], tmp0, dim);
            Add(stateCol[(j + 1U) * dim], stateCol[(j + 1U) * dim], tmp1, dim);
            Add(stateCol[(j + 2U) * dim], stateCol[(j + 2U) * dim], tmp2, dim);
            Add(stateCol[(j + 3U) * dim], stateCol[(j + 3U) * dim], tmp3, dim);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessStep(
        uint32_t stepIdx,
        const LocalTensor<float>& stateCol,
        const LocalTensor<float>& work)
    {
        const uint32_t dim = headDim_;
        const uint32_t vecBase = stepIdx * dim;
        const float alphaVal = alphaTileBuf_.Get<float>().GetValue(stepIdx);
        const float betaVal = betaTileBuf_.Get<float>().GetValue(stepIdx);
        LocalTensor<float> qTile = qTileBuf_.Get<float>();
        LocalTensor<float> kTile = kTileBuf_.Get<float>();
        LocalTensor<float> vTile = vTileBuf_.Get<float>();
        LocalTensor<float> outTile = outTileBuf_.Get<float>();
        LocalTensor<float> predVec = work[0];
        LocalTensor<float> uVec = work[64];

        MatVecColMajor(predVec, stateCol, kTile, vecBase, work, dim);
        Sub(uVec, vTile[vecBase], predVec, dim);
        PipeBarrier<PIPE_V>();
        Muls(uVec, uVec, betaVal, dim);
        PipeBarrier<PIPE_V>();
        UpdateStateColMajor(stateCol, uVec, kTile, vecBase, alphaVal, work, dim);
        MatVecColMajor(outTile[vecBase], stateCol, qTile, vecBase, work, dim);
    }

    __aicore__ inline void ProcessTile(
        uint64_t headSeqOff, uint32_t t0, uint32_t curTile,
        const LocalTensor<float>& stateCol,
        const LocalTensor<float>& work)
    {
        const uint32_t vecElems = curTile * headDim_;
        const uint64_t stepOff = headSeqOff + static_cast<uint64_t>(t0);
        const uint64_t vecOff = stepOff * headDim_;

        LoadRow(qTileBuf_.Get<float>(), qGm_, vecOff, vecElems);
        LoadRow(kTileBuf_.Get<float>(), kGm_, vecOff, vecElems);
        LoadRow(vTileBuf_.Get<float>(), vGm_, vecOff, vecElems);
        LoadRow(alphaTileBuf_.Get<float>(), alphaGm_, stepOff, curTile);
        LoadRow(betaTileBuf_.Get<float>(), betaGm_, stepOff, curTile);
        pipe_barrier(PIPE_ALL);

        for (uint32_t s = 0U; s < curTile; ++s) {
            ProcessStep(s, stateCol, work);
        }

        pipe_barrier(PIPE_ALL);
        StoreRow(outGm_, vecOff, outTileBuf_.Get<float>(), vecElems);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void ProcessHead(uint32_t bh)
    {
        const uint32_t stateElems = headDim_ * headDim_;
        const uint64_t stateOff = static_cast<uint64_t>(bh) * stateElems;
        const uint64_t headSeqOff = static_cast<uint64_t>(bh) * seqLen_;
        LocalTensor<float> stateCol = stateColBuf_.Get<float>();
        LocalTensor<float> stateRow = stateRowBuf_.Get<float>();
        LocalTensor<float> work = vecWorkBuf_.Get<float>();

        LoadRow(stateRow, initStateGm_, stateOff, stateElems);
        pipe_barrier(PIPE_ALL);
        TransposeSquareInUb(stateCol, stateRow, headDim_);
        pipe_barrier(PIPE_ALL);

        for (uint32_t t0 = 0U; t0 < seqLen_; t0 += tileLen_) {
            const uint32_t rem = seqLen_ - t0;
            const uint32_t curTile = (rem < tileLen_) ? rem : tileLen_;
            ProcessTile(headSeqOff, t0, curTile, stateCol, work);
        }

        pipe_barrier(PIPE_ALL);
        TransposeSquareInUb(stateRow, stateCol, headDim_);
        pipe_barrier(PIPE_ALL);
        StoreRow(finalStateGm_, stateOff, stateRow, stateElems);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void LoadRow(
        const LocalTensor<float>& destination,
        const GlobalTensor<float>& source, uint64_t offset, uint32_t elements)
    {
        DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0F};
        DataCopyPad(destination, source[offset], params, pad);
    }

    __aicore__ inline void StoreRow(
        const GlobalTensor<float>& destination, uint64_t offset,
        const LocalTensor<float>& source, uint32_t elements)
    {
        DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(destination[offset], source, params);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> stateColBuf_, stateRowBuf_;
    TBuf<TPosition::VECCALC> qTileBuf_, kTileBuf_, vTileBuf_, outTileBuf_;
    TBuf<TPosition::VECCALC> alphaTileBuf_, betaTileBuf_, vecWorkBuf_;
    GlobalTensor<float> qGm_, kGm_, vGm_, alphaGm_, betaGm_, initStateGm_;
    GlobalTensor<float> outGm_, finalStateGm_;
    uint32_t batchSize_ = 0U;
    uint32_t numHeads_ = 0U;
    uint32_t seqLen_ = 0U;
    uint32_t headDim_ = 0U;
    uint32_t tileLen_ = kMaxTileL;
};

}  // namespace

extern "C" __global__ __aicore__ void gated_deltanet_chunk_scan_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR alpha, GM_ADDR beta, GM_ADDR initState,
    GM_ADDR out, GM_ADDR finalState,
    GatedDeltanetChunkScanTiling tiling)
{
    GatedDeltanetChunkScanKernel kernel;
    kernel.Init(q, k, v, alpha, beta, initState, out, finalState, tiling);
    kernel.Process();
}
