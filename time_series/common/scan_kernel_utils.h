/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_SCAN_KERNEL_UTILS_H
#define TIME_SERIES_SCAN_KERNEL_UTILS_H

#include "kernel_group_utils.h"
#include "vector_gate_utils.h"

namespace timeseries_kernel {

using ScanLoadQueue = AscendC::TQue<AscendC::TPosition::VECIN, 2>;
using ScanStoreQueue = AscendC::TQue<AscendC::TPosition::VECOUT, 2>;

struct ScanQueues {
    ScanLoadQueue load;
    ScanStoreQueue store;

    __aicore__ inline void Init(AscendC::TPipe& pipe, uint32_t inputLength, uint32_t outputLength)
    {
        pipe.InitBuffer(load, 2, inputLength * sizeof(float));
        pipe.InitBuffer(store, 2, outputLength * sizeof(float));
    }
};

struct ScanTensors {
    AscendC::GlobalTensor<float> input;
    AscendC::GlobalTensor<float> weight;
    AscendC::GlobalTensor<float> bias;
    AscendC::GlobalTensor<float> output;
};

struct OscillatorStateBuffers {
    AscendC::TBuf<AscendC::TPosition::VECCALC> input;
    AscendC::TBuf<AscendC::TPosition::VECCALC> position;
    AscendC::TBuf<AscendC::TPosition::VECCALC> velocity;
    AscendC::TBuf<AscendC::TPosition::VECCALC> activation;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acceleration;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;

    __aicore__ inline void Init(AscendC::TPipe& pipe, uint32_t inputLength, uint32_t hidden)
    {
        pipe.InitBuffer(input, inputLength * sizeof(float));
        pipe.InitBuffer(position, hidden * sizeof(float));
        pipe.InitBuffer(velocity, hidden * sizeof(float));
        pipe.InitBuffer(activation, hidden * sizeof(float));
        pipe.InitBuffer(acceleration, hidden * sizeof(float));
        pipe.InitBuffer(scratch, hidden * sizeof(float));
    }
};

__aicore__ inline void LoadAligned(ScanLoadQueue& queue, const AscendC::LocalTensor<float>& dst,
                                  const AscendC::GlobalTensor<float>& src, uint32_t length)
{
    auto tile = queue.AllocTensor<float>();
    AscendC::DataCopy(tile, src, length);
    queue.EnQue(tile);
    tile = queue.DeQue<float>();
    AscendC::Adds(dst, tile, 0.0f, length);
    queue.FreeTensor(tile);
}

__aicore__ inline void LoadWeightRows(ScanLoadQueue& queue, const AscendC::LocalTensor<float>& dst,
                                     const AscendC::GlobalTensor<float>& src, uint32_t rows, uint32_t columns)
{
    for (uint32_t row = 0; row < rows; ++row) {
        const uint64_t offset = static_cast<uint64_t>(row) * columns;
        LoadAligned(queue, dst[offset], src[offset], columns);
    }
}

__aicore__ inline void LoadPadded(ScanLoadQueue& queue, const AscendC::LocalTensor<float>& dst,
                                 const AscendC::GlobalTensor<float>& src, uint32_t length)
{
    auto tile = queue.AllocTensor<float>();
    const AscendC::DataCopyExtParams copy{1U, length * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    const AscendC::DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
    AscendC::DataCopyPad(tile, src, copy, pad);
    queue.EnQue(tile);
    tile = queue.DeQue<float>();
    AscendC::Adds(dst, tile, 0.0f, length);
    queue.FreeTensor(tile);
}

__aicore__ inline void StorePadded(ScanStoreQueue& queue, const AscendC::GlobalTensor<float>& dst,
                                  const AscendC::LocalTensor<float>& src, uint32_t length)
{
    auto tile = queue.AllocTensor<float>();
    AscendC::Adds(tile, src, 0.0f, length);
    queue.EnQue(tile);
    tile = queue.DeQue<float>();
    const AscendC::DataCopyExtParams copy{1U, length * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    AscendC::DataCopyPad(dst, tile, copy);
    queue.FreeTensor(tile);
}

__aicore__ inline void Project(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& weights, const AscendC::LocalTensor<float>& scratch,
                               uint32_t rows, uint32_t stride, uint32_t columns, uint64_t weightOffset = 0U)
{
    AscendC::Duplicate(dst, 0.0f, columns);
    for (uint32_t row = 0; row < rows; ++row) {
        const float value = src.GetValue(row);
        AscendC::Muls(scratch, weights[weightOffset + static_cast<uint64_t>(row) * stride], value, columns);
        AscendC::Add(dst, dst, scratch, columns);
    }
}

} // namespace timeseries_kernel

#endif // TIME_SERIES_SCAN_KERNEL_UTILS_H
