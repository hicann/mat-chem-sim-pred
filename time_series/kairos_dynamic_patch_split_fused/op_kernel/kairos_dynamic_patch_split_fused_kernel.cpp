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
#include "../op_host/kairos_dynamic_patch_split_fused_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kMaxPatchSize = 256U;
constexpr uint32_t kSizeBufBytes = 32U;
constexpr uint32_t kWeightsBufBytes = 32U;
constexpr uint32_t kIndicesBufBytes = 64U;

class KairosDynamicPatchSplitFusedKernel {
public:
    __aicore__ inline KairosDynamicPatchSplitFusedKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR size, GM_ADDR weights, GM_ADDR indices, GM_ADDR toDivide,
        GM_ADDR xOutput, GM_ADDR maskOutput, GM_ADDR sizeOutput, GM_ADDR weightsOutput, GM_ADDR indicesOutput,
        const KairosDynamicPatchSplitFusedTiling& tiling)
    {
        batch_ = tiling.batch;
        inputPatches_ = tiling.input_patches;
        outputPatches_ = tiling.output_patches;
        patchSize_ = tiling.patch_size;
        experts_ = tiling.experts;
        InitGlobalBuffers(
            x, mask, size, weights, indices, toDivide,
            xOutput, maskOutput, sizeOutput, weightsOutput, indicesOutput);
        InitLocalBuffers();
    }

    __aicore__ inline void Process()
    {
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t batchIdx = block; batchIdx < batch_; batchIdx += blocks) {
            ProcessBatch(batchIdx);
        }
    }

private:
    __aicore__ inline void InitGlobalBuffers(
        GM_ADDR x, GM_ADDR mask, GM_ADDR size, GM_ADDR weights, GM_ADDR indices, GM_ADDR toDivide,
        GM_ADDR xOutput, GM_ADDR maskOutput, GM_ADDR sizeOutput, GM_ADDR weightsOutput, GM_ADDR indicesOutput)
    {
        const uint64_t inRows = static_cast<uint64_t>(batch_) * inputPatches_;
        const uint64_t outRows = static_cast<uint64_t>(batch_) * outputPatches_;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), inRows * patchSize_);
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mask), inRows * patchSize_);
        sizeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(size), inRows);
        weightsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights), inRows * experts_);
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices), inRows * experts_);
        divideGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(toDivide), inRows);
        xOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xOutput), outRows * patchSize_);
        maskOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(maskOutput), outRows * patchSize_);
        sizeOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sizeOutput), outRows);
        weightsOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(weightsOutput), outRows * experts_);
        indicesOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(indicesOutput), outRows * experts_);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        pipe_.InitBuffer(xBuf_, kMaxPatchSize * sizeof(float));
        pipe_.InitBuffer(maskBuf_, kMaxPatchSize * sizeof(float));
        pipe_.InitBuffer(xOutBuf_, kMaxPatchSize * sizeof(float));
        pipe_.InitBuffer(maskOutBuf_, kMaxPatchSize * sizeof(float));
        pipe_.InitBuffer(sizeOutBuf_, kSizeBufBytes);
        pipe_.InitBuffer(weightsOutBuf_, kWeightsBufBytes);
        pipe_.InitBuffer(indicesOutBuf_, kIndicesBufBytes);
    }

    __aicore__ inline int64_t ClampSize(int64_t rawSize) const
    {
        if (rawSize <= 0) {
            return 0;
        }
        const int64_t maxSize = static_cast<int64_t>(patchSize_);
        return rawSize > maxSize ? maxSize : rawSize;
    }

    __aicore__ inline void SplitAndStoreHalves(
        uint32_t batchIdx,
        uint32_t& outPatch,
        uint64_t inRow,
        int64_t rawSize,
        const LocalTensor<float>& xIn,
        const LocalTensor<float>& maskIn)
    {
        const int64_t safeSize = ClampSize(rawSize);
        const int64_t firstSize = safeSize / 2;
        LocalTensor<float> xOut = xOutBuf_.Get<float>();
        LocalTensor<float> maskOut = maskOutBuf_.Get<float>();

        Duplicate(xOut, 0.0F, static_cast<int32_t>(patchSize_));
        Duplicate(maskOut, 0.0F, static_cast<int32_t>(patchSize_));
        pipe_barrier(PIPE_ALL);
        for (int64_t elem = 0; elem < firstSize; ++elem) {
            xOut.SetValue(elem, xIn.GetValue(elem));
            maskOut.SetValue(elem, maskIn.GetValue(elem));
        }
        StoreRow(batchIdx, outPatch, xOut, maskOut, firstSize, inRow, true);
        ++outPatch;

        Duplicate(xOut, 0.0F, static_cast<int32_t>(patchSize_));
        Duplicate(maskOut, 0.0F, static_cast<int32_t>(patchSize_));
        pipe_barrier(PIPE_ALL);
        for (int64_t elem = firstSize; elem < safeSize; ++elem) {
            xOut.SetValue(elem - firstSize, xIn.GetValue(elem));
            maskOut.SetValue(elem - firstSize, maskIn.GetValue(elem));
        }
        StoreRow(batchIdx, outPatch, xOut, maskOut, safeSize - firstSize, inRow, true);
        ++outPatch;
    }

    __aicore__ inline void ProcessBatch(uint32_t batchIdx)
    {
        LocalTensor<float> xIn = xBuf_.Get<float>();
        LocalTensor<float> maskIn = maskBuf_.Get<float>();
        LocalTensor<float> xOut = xOutBuf_.Get<float>();
        LocalTensor<float> maskOut = maskOutBuf_.Get<float>();
        uint32_t outPatch = 0U;

        for (uint32_t inPatch = 0U; inPatch < inputPatches_; ++inPatch) {
            const uint64_t inRow = static_cast<uint64_t>(batchIdx) * inputPatches_ + inPatch;
            const uint64_t inOff = inRow * patchSize_;
            DataCopy(xIn, xGm_[inOff], patchSize_);
            DataCopy(maskIn, maskGm_[inOff], patchSize_);
            pipe_barrier(PIPE_ALL);
            const int64_t curSize = sizeGm_.GetValue(inRow);
            if (divideGm_.GetValue(inRow) != 0U) {
                SplitAndStoreHalves(batchIdx, outPatch, inRow, curSize, xIn, maskIn);
            } else {
                StoreRow(batchIdx, outPatch, xIn, maskIn, curSize, inRow, true);
                ++outPatch;
            }
        }

        Duplicate(xOut, 0.0F, static_cast<int32_t>(patchSize_));
        Duplicate(maskOut, 0.0F, static_cast<int32_t>(patchSize_));
        pipe_barrier(PIPE_ALL);
        while (outPatch < outputPatches_) {
            StoreRow(batchIdx, outPatch, xOut, maskOut, 0, 0ULL, false);
            ++outPatch;
        }
    }

    __aicore__ inline void StoreRow(
        uint32_t batchIdx,
        uint32_t outPatch,
        const LocalTensor<float>& xRow,
        const LocalTensor<float>& maskRow,
        int64_t outSize,
        uint64_t inRow,
        bool validInputRow)
    {
        if (outPatch >= outputPatches_) {
            return;
        }
        const uint64_t outRow = static_cast<uint64_t>(batchIdx) * outputPatches_ + outPatch;
        const uint64_t outOff = outRow * patchSize_;
        LocalTensor<int64_t> sizeOut = sizeOutBuf_.Get<int64_t>();
        LocalTensor<float> weightsOut = weightsOutBuf_.Get<float>();
        LocalTensor<int64_t> indicesOut = indicesOutBuf_.Get<int64_t>();
        pipe_barrier(PIPE_ALL);
        DataCopy(xOutGm_[outOff], xRow, patchSize_);
        DataCopy(maskOutGm_[outOff], maskRow, patchSize_);
        sizeOut.SetValue(0U, outSize);
        FillRouterRow(weightsOut, indicesOut, inRow, validInputRow);
        pipe_barrier(PIPE_ALL);
        DataCopyExtParams sizeCopy{1U, static_cast<uint32_t>(sizeof(int64_t)), 0U, 0U, 0U};
        DataCopyPad(sizeOutGm_[outRow], sizeOut, sizeCopy);
        DataCopyExtParams wCopy{1U, experts_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(weightsOutGm_[outRow * experts_], weightsOut, wCopy);
        DataCopyExtParams iCopy{1U, experts_ * static_cast<uint32_t>(sizeof(int64_t)), 0U, 0U, 0U};
        DataCopyPad(indicesOutGm_[outRow * experts_], indicesOut, iCopy);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void FillRouterRow(
        const LocalTensor<float>& weightsOut,
        const LocalTensor<int64_t>& indicesOut,
        uint64_t inRow,
        bool validInputRow)
    {
        for (uint32_t exp = 0U; exp < experts_; ++exp) {
            if (validInputRow) {
                weightsOut.SetValue(exp, weightsGm_.GetValue(inRow * experts_ + exp));
                indicesOut.SetValue(exp, indicesGm_.GetValue(inRow * experts_ + exp));
            } else {
                weightsOut.SetValue(exp, 0.0F);
                indicesOut.SetValue(exp, 0);
            }
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_, maskBuf_, xOutBuf_, maskOutBuf_;
    TBuf<TPosition::VECCALC> sizeOutBuf_, weightsOutBuf_, indicesOutBuf_;
    GlobalTensor<float> xGm_, maskGm_, weightsGm_, xOutGm_, maskOutGm_, weightsOutGm_;
    GlobalTensor<int64_t> sizeGm_, indicesGm_, sizeOutGm_, indicesOutGm_;
    GlobalTensor<uint8_t> divideGm_;
    uint32_t batch_ = 0U;
    uint32_t inputPatches_ = 0U;
    uint32_t outputPatches_ = 0U;
    uint32_t patchSize_ = 128U;
    uint32_t experts_ = 3U;
};

}  // namespace

extern "C" __global__ __aicore__ void kairos_dynamic_patch_split_fused_kernel(
    GM_ADDR x, GM_ADDR mask, GM_ADDR size, GM_ADDR weights, GM_ADDR indices, GM_ADDR toDivide,
    GM_ADDR xOutput, GM_ADDR maskOutput, GM_ADDR sizeOutput, GM_ADDR weightsOutput, GM_ADDR indicesOutput,
    KairosDynamicPatchSplitFusedTiling tiling)
{
    KairosDynamicPatchSplitFusedKernel kernel;
    kernel.Init(
        x, mask, size, weights, indices, toDivide,
        xOutput, maskOutput, sizeOutput, weightsOutput, indicesOutput, tiling);
    kernel.Process();
}
