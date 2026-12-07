/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_ELEMENTWISE_KERNEL_UTILS_H
#define TIME_SERIES_ELEMENTWISE_KERNEL_UTILS_H

#include "kernel_operator.h"

namespace timeseries_kernel {

constexpr uint32_t kElementwiseTile = 1024U;
constexpr int32_t kQueueDepth = 2;

using TileInputQueue = AscendC::TQue<AscendC::TPosition::VECIN, kQueueDepth>;
using TileOutputQueue = AscendC::TQue<AscendC::TPosition::VECOUT, kQueueDepth>;

struct TileRange {
    uint32_t offset;
    uint32_t length;
};

__aicore__ inline TileRange GetTileRange(uint32_t length)
{
    uint32_t blocks = AscendC::GetBlockNum();
    if (blocks == 0U) {
        blocks = 1U;
    }
    const uint64_t perBlock = (static_cast<uint64_t>(length) + blocks - 1U) / blocks;
    const uint64_t padded = ((perBlock + kElementwiseTile - 1U) / kElementwiseTile) * kElementwiseTile;
    const uint64_t offset = AscendC::GetBlockIdx() * padded;
    if (offset >= length) {
        return {0U, 0U};
    }
    const uint32_t remaining = length - static_cast<uint32_t>(offset);
    return {static_cast<uint32_t>(offset), remaining < padded ? remaining : static_cast<uint32_t>(padded)};
}

__aicore__ inline void BindTensor(AscendC::GlobalTensor<float>& tensor, GM_ADDR addr, const TileRange& range)
{
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(addr) + range.offset, range.length);
}

__aicore__ inline void InitInput(AscendC::TPipe& pipe, TileInputQueue& queue)
{
    pipe.InitBuffer(queue, kQueueDepth, kElementwiseTile * sizeof(float));
}

__aicore__ inline void InitOutput(AscendC::TPipe& pipe, TileOutputQueue& queue,
                                  AscendC::TBuf<AscendC::TPosition::VECCALC>& scratch)
{
    pipe.InitBuffer(queue, kQueueDepth, kElementwiseTile * sizeof(float));
    pipe.InitBuffer(scratch, kElementwiseTile * sizeof(float));
}

__aicore__ inline void CopyTileIn(TileInputQueue& queue, const AscendC::GlobalTensor<float>& in, uint32_t length)
{
    auto tile = queue.AllocTensor<float>();
    AscendC::DataCopy(tile, in, length);
    queue.EnQue(tile);
}

__aicore__ inline void CopyTileOut(TileOutputQueue& queue, const AscendC::GlobalTensor<float>& out, uint32_t length)
{
    auto tile = queue.DeQue<float>();
    AscendC::DataCopy(out, tile, length);
    queue.FreeTensor(tile);
}

// Pair the queue and GM view for one input. Each queue retains its own DMA order.
struct TileInput {
    AscendC::GlobalTensor<float> tensor;
    TileInputQueue queue;

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        CopyTileIn(queue, tensor[offset], length);
    }

    __aicore__ inline AscendC::LocalTensor<float> Take()
    {
        return queue.DeQue<float>();
    }

    __aicore__ inline void Release(AscendC::LocalTensor<float>& tile)
    {
        queue.FreeTensor(tile);
    }
};

struct TileInputBinding {
    TileInput& input;
    GM_ADDR addr;
};

class ElementwiseBuffers {
public:
    template <bool clipTail, typename... Bindings>
    __aicore__ inline void Init(uint32_t totalLength, GM_ADDR out, const Bindings&... bindings)
    {
        auto range = GetTileRange(totalLength);
        if (range.length == 0U) {
            if (clipTail) {
                return;
            }
            range = {0U, kElementwiseTile};
        }
        length_ = range.length;
        (BindTensor(bindings.input.tensor, bindings.addr, range), ...);
        BindTensor(out_, out, range);
        (InitInput(pipe_, bindings.input.queue), ...);
        InitOutput(pipe_, outQueue_, scratch_);
    }

    __aicore__ inline uint32_t Length() const { return length_; }

    __aicore__ inline AscendC::LocalTensor<float> Output() { return outQueue_.AllocTensor<float>(); }
    __aicore__ inline AscendC::LocalTensor<float> Scratch() { return scratch_.Get<float>(); }

    __aicore__ inline void Enqueue(AscendC::LocalTensor<float>& tile)
    {
        outQueue_.EnQue<float>(tile);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        CopyTileOut(outQueue_, out_[offset], length);
    }

private:
    AscendC::TPipe pipe_;
    TileOutputQueue outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch_;
    AscendC::GlobalTensor<float> out_;
    uint32_t length_{0U};
};

__aicore__ inline float GetTileScale(uint32_t attr, uint32_t defaultAttr)
{
    return 1.0f / static_cast<float>(static_cast<int32_t>(attr > 0U ? attr : defaultAttr));
}

template <bool clipTail, typename Kernel>
__aicore__ inline void ProcessTiles(Kernel& kernel, uint32_t coreLength)
{
    const uint32_t tiles = coreLength / kElementwiseTile + (coreLength % kElementwiseTile != 0U);
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t offset = i * kElementwiseTile;
        const uint32_t remaining = coreLength - offset;
        const uint32_t length = clipTail && remaining < kElementwiseTile ? remaining : kElementwiseTile;
        kernel.CopyIn(offset, length);
        kernel.Compute(length);
        kernel.CopyOut(offset, length);
    }
}

} // namespace timeseries_kernel

#endif // TIME_SERIES_ELEMENTWISE_KERNEL_UTILS_H
