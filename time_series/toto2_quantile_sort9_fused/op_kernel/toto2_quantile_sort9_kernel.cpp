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
#ifndef TOTO2_SORT9_OPP
#include "toto2_quantile_sort9_tiling.h"
#endif
using namespace AscendC;
namespace {
constexpr uint32_t kQuantiles = 9U;
constexpr uint32_t kTile = 128U;
class Toto2QuantileSort9Kernel {
public:
    __aicore__ inline Toto2QuantileSort9Kernel() = default;
    template <typename Tiling>
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const Tiling& tiling)
    {
        groups_ = tiling.groups;
        inputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(input),
            static_cast<uint64_t>(kQuantiles) * groups_);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(output),
            static_cast<uint64_t>(kQuantiles) * groups_);
        pipe_.InitBuffer(valuesBuffer_, kQuantiles * kTile * sizeof(float));
        pipe_.InitBuffer(minimumBuffer_, kTile * sizeof(float));
        pipe_.InitBuffer(maximumBuffer_, kTile * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        LocalTensor<float> values = valuesBuffer_.Get<float>();
        LocalTensor<float> minimum = minimumBuffer_.Get<float>();
        LocalTensor<float> maximum = maximumBuffer_.Get<float>();
        const uint32_t tiles = (groups_ + kTile - 1U) / kTile;
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t tile = block; tile < tiles; tile += blocks) {
            const uint32_t start = tile * kTile;
            const uint32_t count = start + kTile <= groups_
                ? kTile : groups_ - start;
            const uint32_t alignedCount = ((count + 7U) / 8U) * 8U;
            for (uint32_t quantile = 0U; quantile < kQuantiles; ++quantile) {
                LoadRow(
                    values[quantile * kTile], inputGm_,
                    static_cast<uint64_t>(quantile) * groups_ + start, count);
            }
            pipe_barrier(PIPE_ALL);
            // One redundant phase avoids a final-pair hazard on the vector pipe.
            for (uint32_t phase = 0U; phase <= kQuantiles; ++phase) {
                const uint32_t first = phase & 1U;
                for (uint32_t left = first;
                     left + 1U < kQuantiles;
                     left += 2U) {
                    LocalTensor<float> leftValues = values[left * kTile];
                    LocalTensor<float> rightValues = values[(left + 1U) * kTile];
                    Min(minimum, leftValues, rightValues, count);
                    Max(maximum, leftValues, rightValues, count);
                    pipe_barrier(PIPE_ALL);
                    DataCopy(leftValues, minimum, alignedCount);
                    DataCopy(rightValues, maximum, alignedCount);
                    pipe_barrier(PIPE_ALL);
                }
            }
            for (uint32_t quantile = 0U; quantile < kQuantiles; ++quantile) {
                StoreRow(
                    outputGm_,
                    static_cast<uint64_t>(quantile) * groups_ + start,
                    values[quantile * kTile], count);
            }
            pipe_barrier(PIPE_ALL);
        }
    }
private:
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
    TBuf<TPosition::VECCALC> valuesBuffer_, minimumBuffer_, maximumBuffer_;
    GlobalTensor<float> inputGm_, outputGm_;
    uint32_t groups_ = 0U;
};
}
#ifndef TOTO2_SORT9_OPP
extern "C" __global__ __aicore__ void toto2_quantile_sort9_kernel(
    GM_ADDR input, GM_ADDR output, Toto2QuantileSort9Tiling tiling)
{
    Toto2QuantileSort9Kernel kernel;
    kernel.Init(input, output, tiling);
    kernel.Process();
}
#endif
