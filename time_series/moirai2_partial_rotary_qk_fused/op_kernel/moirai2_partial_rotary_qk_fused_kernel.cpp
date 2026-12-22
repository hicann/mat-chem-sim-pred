/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "../op_host/moirai2_partial_rotary_qk_fused_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kMaxTileSeq = 8U;
constexpr uint32_t kMaxHeadDim = 256U;
constexpr uint32_t kMaxRotaryDim = 256U;
constexpr uint32_t kMaxPairs = 128U;
constexpr uint32_t kMaxTileGroupElems = kMaxTileSeq * kMaxHeadDim;
constexpr uint32_t kMaxTileRotaryElems = kMaxTileSeq * kMaxRotaryDim;
constexpr uint32_t kMaxTilePairElems = kMaxTileSeq * kMaxPairs;

class Moirai2PartialRotaryQkFusedKernel {
public:
    __aicore__ inline Moirai2PartialRotaryQkFusedKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR cosine,
        GM_ADDR sine,
        GM_ADDR sequenceId,
        GM_ADDR queryOutput,
        GM_ADDR keyOutput,
        const Moirai2PartialRotaryQkFusedTiling& tiling)
    {
        batch_ = tiling.batch;
        heads_ = tiling.heads;
        sequenceLength_ = tiling.sequence_length;
        headDim_ = tiling.head_dim;
        rotaryDim_ = tiling.rotary_dim;
        tableLength_ = tiling.table_length;
        InitGlobalBuffers(query, key, cosine, sine, sequenceId, queryOutput, keyOutput);
        InitLocalBuffers();
    }

    __aicore__ inline void Process()
    {
        PrepareOffsetTables();
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        if (batch_ >= 16U && blocks <= batch_) {
            ProcessBatchParallel(block, blocks);
        } else {
            ProcessGroupParallel(block, blocks);
        }
    }

private:
    __aicore__ inline void InitGlobalBuffers(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR cosine,
        GM_ADDR sine,
        GM_ADDR sequenceId,
        GM_ADDR queryOutput,
        GM_ADDR keyOutput)
    {
        const uint64_t qkElems =
            static_cast<uint64_t>(batch_) * heads_ * sequenceLength_ * headDim_;
        const uint64_t tblElems = static_cast<uint64_t>(tableLength_) * rotaryDim_;
        const uint64_t seqElems = static_cast<uint64_t>(batch_) * sequenceLength_;
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(query), qkElems);
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key), qkElems);
        cosineGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cosine), tblElems);
        sineGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sine), tblElems);
        sequenceIdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sequenceId), seqElems);
        queryOutputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(queryOutput), qkElems);
        keyOutputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(keyOutput), qkElems);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        pipe_.InitBuffer(queryBuf_, kMaxTileGroupElems * sizeof(float));
        pipe_.InitBuffer(keyBuf_, kMaxTileGroupElems * sizeof(float));
        pipe_.InitBuffer(cosBuf_, kMaxTileRotaryElems * sizeof(float));
        pipe_.InitBuffer(sinBuf_, kMaxTileRotaryElems * sizeof(float));
        pipe_.InitBuffer(evenBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(oddBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(cosEvenBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(cosOddBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(sinEvenBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(sinOddBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(tempEvenBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(tempOddBuf_, kMaxTilePairElems * sizeof(float));
        pipe_.InitBuffer(resBuf_, kMaxTileRotaryElems * sizeof(float));
        pipe_.InitBuffer(rotBuf_, kMaxTileRotaryElems * sizeof(float));
        pipe_.InitBuffer(valEvenOffBuf_, kMaxTilePairElems * sizeof(uint32_t));
        pipe_.InitBuffer(valOddOffBuf_, kMaxTilePairElems * sizeof(uint32_t));
        pipe_.InitBuffer(tblEvenOffBuf_, kMaxTilePairElems * sizeof(uint32_t));
        pipe_.InitBuffer(tblOddOffBuf_, kMaxTilePairElems * sizeof(uint32_t));
        pipe_.InitBuffer(interleaveOffBuf_, kMaxTileRotaryElems * sizeof(uint32_t));
    }

    __aicore__ inline void PrepareOffsetTables()
    {
        LocalTensor<uint32_t> valEvenOff = valEvenOffBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> valOddOff = valOddOffBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> tblEvenOff = tblEvenOffBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> tblOddOff = tblOddOffBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> interleaveOff = interleaveOffBuf_.Get<uint32_t>();
        Duplicate(valEvenOff.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(kMaxTilePairElems));
        Duplicate(valOddOff.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(kMaxTilePairElems));
        Duplicate(tblEvenOff.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(kMaxTilePairElems));
        Duplicate(tblOddOff.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(kMaxTilePairElems));
        Duplicate(
            interleaveOff.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(kMaxTileRotaryElems));
        pipe_barrier(PIPE_ALL);
        const uint32_t rotaryPairs = rotaryDim_ / 2U;
        for (uint32_t s = 0U; s < kMaxTileSeq; ++s) {
            for (uint32_t p = 0U; p < rotaryPairs; ++p) {
                const uint32_t idx = s * rotaryPairs + p;
                valEvenOff.SetValue(idx, (s * headDim_ + 2U * p) * 4U);
                valOddOff.SetValue(idx, (s * headDim_ + 2U * p + 1U) * 4U);
                tblEvenOff.SetValue(idx, (s * rotaryDim_ + 2U * p) * 4U);
                tblOddOff.SetValue(idx, (s * rotaryDim_ + 2U * p + 1U) * 4U);
                interleaveOff.SetValue(s * rotaryDim_ + 2U * p, idx * 4U);
                interleaveOff.SetValue(
                    s * rotaryDim_ + 2U * p + 1U, (kMaxTilePairElems + idx) * 4U);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline uint32_t ClampPosition(int64_t pos) const
    {
        if (pos <= 0) {
            return 0U;
        }
        const int64_t maxPos = static_cast<int64_t>(tableLength_) - 1;
        return pos >= maxPos ? static_cast<uint32_t>(maxPos) : static_cast<uint32_t>(pos);
    }

    __aicore__ inline void LoadTileTrig(uint32_t batchIdx, uint32_t seqStart, uint32_t tileLen)
    {
        LocalTensor<float> cos = cosBuf_.Get<float>();
        LocalTensor<float> sin = sinBuf_.Get<float>();
        for (uint32_t s = 0U; s < tileLen; ++s) {
            const uint64_t idOff =
                static_cast<uint64_t>(batchIdx) * sequenceLength_ + seqStart + s;
            const uint32_t pos = ClampPosition(sequenceIdGm_.GetValue(idOff));
            const uint64_t tblOff = static_cast<uint64_t>(pos) * rotaryDim_;
            DataCopy(cos[s * rotaryDim_], cosineGm_[tblOff], rotaryDim_);
            DataCopy(sin[s * rotaryDim_], sineGm_[tblOff], rotaryDim_);
        }
        pipe_barrier(PIPE_ALL);
        const uint32_t pairElems = tileLen * (rotaryDim_ / 2U);
        const uint32_t alignedPairs = ((pairElems + 7U) / 8U) * 8U;
        LocalTensor<uint32_t> tblEvenOff = tblEvenOffBuf_.Get<uint32_t>();
        LocalTensor<uint32_t> tblOddOff = tblOddOffBuf_.Get<uint32_t>();
        Gather(cosEvenBuf_.Get<float>(), cos, tblEvenOff, 0U, alignedPairs);
        Gather(cosOddBuf_.Get<float>(), cos, tblOddOff, 0U, alignedPairs);
        Gather(sinEvenBuf_.Get<float>(), sin, tblEvenOff, 0U, alignedPairs);
        Gather(sinOddBuf_.Get<float>(), sin, tblOddOff, 0U, alignedPairs);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void RotateTensorTile(const LocalTensor<float>& values, uint32_t tileLen)
    {
        const uint32_t pairElems = tileLen * (rotaryDim_ / 2U);
        const uint32_t alignedPairs = ((pairElems + 7U) / 8U) * 8U;
        const uint32_t rotaryElems = tileLen * rotaryDim_;
        const int32_t vecPairs = static_cast<int32_t>(alignedPairs);
        LocalTensor<float> even = evenBuf_.Get<float>();
        LocalTensor<float> odd = oddBuf_.Get<float>();
        LocalTensor<float> res = resBuf_.Get<float>();
        LocalTensor<float> resEven = res;
        LocalTensor<float> resOdd = res[kMaxTilePairElems];
        LocalTensor<float> tempEven = tempEvenBuf_.Get<float>();
        LocalTensor<float> tempOdd = tempOddBuf_.Get<float>();
        LocalTensor<float> rotated = rotBuf_.Get<float>();
        Gather(even, values, valEvenOffBuf_.Get<uint32_t>(), 0U, alignedPairs);
        Gather(odd, values, valOddOffBuf_.Get<uint32_t>(), 0U, alignedPairs);
        pipe_barrier(PIPE_ALL);
        Mul(resEven, cosEvenBuf_.Get<float>(), even, vecPairs);
        Mul(tempOdd, sinEvenBuf_.Get<float>(), odd, vecPairs);
        Mul(resOdd, cosOddBuf_.Get<float>(), odd, vecPairs);
        Mul(tempEven, sinOddBuf_.Get<float>(), even, vecPairs);
        pipe_barrier(PIPE_ALL);
        Sub(resEven, resEven, tempOdd, vecPairs);
        Add(resOdd, resOdd, tempEven, vecPairs);
        pipe_barrier(PIPE_ALL);
        Gather(rotated, res, interleaveOffBuf_.Get<uint32_t>(), 0U, rotaryElems);
        pipe_barrier(PIPE_ALL);
        for (uint32_t s = 0U; s < tileLen; ++s) {
            Adds(
                values[s * headDim_],
                rotated[s * rotaryDim_],
                0.0f,
                static_cast<int32_t>(rotaryDim_));
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void ProcessHeadTile(uint32_t group, uint32_t seqStart, uint32_t tileLen)
    {
        const uint32_t groupElems = tileLen * headDim_;
        const uint64_t rowBase =
            (static_cast<uint64_t>(group) * sequenceLength_ + seqStart) * headDim_;
        LocalTensor<float> q = queryBuf_.Get<float>();
        LocalTensor<float> k = keyBuf_.Get<float>();
        DataCopy(q, queryGm_[rowBase], groupElems);
        DataCopy(k, keyGm_[rowBase], groupElems);
        pipe_barrier(PIPE_ALL);
        RotateTensorTile(q, tileLen);
        RotateTensorTile(k, tileLen);
        DataCopy(queryOutputGm_[rowBase], q, groupElems);
        DataCopy(keyOutputGm_[rowBase], k, groupElems);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void ProcessBatchParallel(uint32_t block, uint32_t blocks)
    {
        for (uint32_t batchIdx = block; batchIdx < batch_; batchIdx += blocks) {
            for (uint32_t seqStart = 0U; seqStart < sequenceLength_; seqStart += kMaxTileSeq) {
                const uint32_t rem = sequenceLength_ - seqStart;
                const uint32_t tileLen = rem < kMaxTileSeq ? rem : kMaxTileSeq;
                LoadTileTrig(batchIdx, seqStart, tileLen);
                for (uint32_t headIdx = 0U; headIdx < heads_; ++headIdx) {
                    ProcessHeadTile(batchIdx * heads_ + headIdx, seqStart, tileLen);
                }
            }
        }
    }

    __aicore__ inline void ProcessGroupParallel(uint32_t block, uint32_t blocks)
    {
        const uint32_t groups = batch_ * heads_;
        for (uint32_t group = block; group < groups; group += blocks) {
            const uint32_t batchIdx = group / heads_;
            for (uint32_t seqStart = 0U; seqStart < sequenceLength_; seqStart += kMaxTileSeq) {
                const uint32_t rem = sequenceLength_ - seqStart;
                const uint32_t tileLen = rem < kMaxTileSeq ? rem : kMaxTileSeq;
                LoadTileTrig(batchIdx, seqStart, tileLen);
                ProcessHeadTile(group, seqStart, tileLen);
            }
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> queryBuf_, keyBuf_, cosBuf_, sinBuf_;
    TBuf<TPosition::VECCALC> evenBuf_, oddBuf_, cosEvenBuf_, cosOddBuf_, sinEvenBuf_, sinOddBuf_;
    TBuf<TPosition::VECCALC> tempEvenBuf_, tempOddBuf_, resBuf_, rotBuf_;
    TBuf<TPosition::VECCALC> valEvenOffBuf_, valOddOffBuf_, tblEvenOffBuf_, tblOddOffBuf_;
    TBuf<TPosition::VECCALC> interleaveOffBuf_;
    GlobalTensor<float> queryGm_, keyGm_, cosineGm_, sineGm_, queryOutputGm_, keyOutputGm_;
    GlobalTensor<int64_t> sequenceIdGm_;
    uint32_t batch_ = 0U;
    uint32_t heads_ = 0U;
    uint32_t sequenceLength_ = 0U;
    uint32_t headDim_ = 0U;
    uint32_t rotaryDim_ = 0U;
    uint32_t tableLength_ = 0U;
};

}  // namespace

extern "C" __global__ __aicore__ void moirai2_partial_rotary_qk_fused_kernel(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR cosine,
    GM_ADDR sine,
    GM_ADDR sequenceId,
    GM_ADDR queryOutput,
    GM_ADDR keyOutput,
    Moirai2PartialRotaryQkFusedTiling tiling)
{
    Moirai2PartialRotaryQkFusedKernel kernel;
    kernel.Init(query, key, cosine, sine, sequenceId, queryOutput, keyOutput, tiling);
    kernel.Process();
}
