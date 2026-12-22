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
#include "../op_host/kairos_patch_metadata_expand_fused_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kMaxOutputPatches = 512U;

class KairosPatchMetadataExpandFusedKernel {
public:
    __aicore__ inline KairosPatchMetadataExpandFusedKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR parentMapping,
        GM_ADDR positionMapping,
        GM_ADDR routingLevels,
        GM_ADDR toDivide,
        GM_ADDR outputParent,
        GM_ADDR outputPosition,
        GM_ADDR outputRouting,
        const KairosPatchMetadataExpandFusedTiling& tiling)
    {
        batch_ = tiling.batch;
        inputPatches_ = tiling.input_patches;
        outputPatches_ = tiling.output_patches;
        const uint64_t inRows = static_cast<uint64_t>(batch_) * inputPatches_;
        const uint64_t outRows = static_cast<uint64_t>(batch_) * outputPatches_;
        parentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(parentMapping), inRows);
        positionGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(positionMapping), inRows * 2U);
        routingGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routingLevels), inRows);
        divideGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(toDivide), inRows);
        outParentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outputParent), outRows);
        outPositionGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(outputPosition), outRows * 2U);
        outRoutingGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outputRouting), outRows);
        pipe_.InitBuffer(parentOutBuf_, kMaxOutputPatches * sizeof(int64_t));
        pipe_.InitBuffer(posOutBuf_, kMaxOutputPatches * 2U * sizeof(int64_t));
        pipe_.InitBuffer(routingOutBuf_, kMaxOutputPatches * sizeof(int64_t));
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
    __aicore__ inline int64_t FloorMidpoint(int64_t start, int64_t end) const
    {
        return (start >> 1) + (end >> 1) + (start & end & 1LL);
    }

    __aicore__ inline void ResetOutputBuffers(
        const LocalTensor<int64_t>& parOut,
        const LocalTensor<int64_t>& posOut,
        const LocalTensor<int64_t>& routOut)
    {
        for (uint32_t p = 0U; p < outputPatches_; ++p) {
            parOut.SetValue(p, -1);
            routOut.SetValue(p, -1);
            posOut.SetValue(p * 2U, 0);
            posOut.SetValue(p * 2U + 1U, 0);
        }
    }

    __aicore__ inline void StoreEntry(
        const LocalTensor<int64_t>& parOut,
        const LocalTensor<int64_t>& posOut,
        const LocalTensor<int64_t>& routOut,
        uint32_t dst,
        int64_t parVal,
        int64_t start,
        int64_t end,
        int64_t routVal)
    {
        if (dst >= outputPatches_) {
            return;
        }
        parOut.SetValue(dst, parVal);
        routOut.SetValue(dst, routVal);
        posOut.SetValue(dst * 2U, start);
        posOut.SetValue(dst * 2U + 1U, end);
    }

    __aicore__ inline void ProcessBatch(uint32_t batchIdx)
    {
        LocalTensor<int64_t> parOut = parentOutBuf_.Get<int64_t>();
        LocalTensor<int64_t> posOut = posOutBuf_.Get<int64_t>();
        LocalTensor<int64_t> routOut = routingOutBuf_.Get<int64_t>();
        ResetOutputBuffers(parOut, posOut, routOut);

        uint32_t dst = 0U;
        for (uint32_t p = 0U; p < inputPatches_; ++p) {
            const uint64_t inIdx = static_cast<uint64_t>(batchIdx) * inputPatches_ + p;
            const int64_t parVal = parentGm_.GetValue(inIdx);
            const int64_t start = positionGm_.GetValue(inIdx * 2U);
            const int64_t end = positionGm_.GetValue(inIdx * 2U + 1U);
            const int64_t routVal = routingGm_.GetValue(inIdx);
            if (divideGm_.GetValue(inIdx) != 0U) {
                const int64_t mid = FloorMidpoint(start, end);
                StoreEntry(parOut, posOut, routOut, dst, parVal, start, mid, routVal);
                ++dst;
                StoreEntry(parOut, posOut, routOut, dst, parVal, mid, end, routVal);
                ++dst;
            } else {
                StoreEntry(parOut, posOut, routOut, dst, parVal, start, end, routVal);
                ++dst;
            }
        }
        FlushBatchOutputs(batchIdx, parOut, posOut, routOut);
    }

    __aicore__ inline void FlushBatchOutputs(
        uint32_t batchIdx,
        const LocalTensor<int64_t>& parOut,
        const LocalTensor<int64_t>& posOut,
        const LocalTensor<int64_t>& routOut)
    {
        const uint64_t outBase = static_cast<uint64_t>(batchIdx) * outputPatches_;
        const uint32_t rowBytes = outputPatches_ * static_cast<uint32_t>(sizeof(int64_t));
        pipe_barrier(PIPE_ALL);
        DataCopyExtParams rowCopy{1U, rowBytes, 0U, 0U, 0U};
        DataCopyExtParams posCopy{1U, rowBytes * 2U, 0U, 0U, 0U};
        DataCopyPad(outParentGm_[outBase], parOut, rowCopy);
        DataCopyPad(outPositionGm_[outBase * 2U], posOut, posCopy);
        DataCopyPad(outRoutingGm_[outBase], routOut, rowCopy);
        pipe_barrier(PIPE_ALL);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> parentOutBuf_, posOutBuf_, routingOutBuf_;
    GlobalTensor<int64_t> parentGm_, positionGm_, routingGm_;
    GlobalTensor<uint8_t> divideGm_;
    GlobalTensor<int64_t> outParentGm_, outPositionGm_, outRoutingGm_;
    uint32_t batch_ = 0U;
    uint32_t inputPatches_ = 0U;
    uint32_t outputPatches_ = 0U;
};

}  // namespace

extern "C" __global__ __aicore__ void kairos_patch_metadata_expand_fused_kernel(
    GM_ADDR parentMapping,
    GM_ADDR positionMapping,
    GM_ADDR routingLevels,
    GM_ADDR toDivide,
    GM_ADDR outputParent,
    GM_ADDR outputPosition,
    GM_ADDR outputRouting,
    KairosPatchMetadataExpandFusedTiling tiling)
{
    KairosPatchMetadataExpandFusedKernel kernel;
    kernel.Init(
        parentMapping, positionMapping, routingLevels, toDivide,
        outputParent, outputPosition, outputRouting, tiling);
    kernel.Process();
}
