/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GATHER_RAGGED_DENSE_IMPL_H_
#define MATTERGEN_GATHER_RAGGED_DENSE_IMPL_H_

#include "../../common/mattergen_device_run_utils.h"
#include "kernel_operator.h"
#include "mattergen_gather_ragged_dense_tiling.h"

namespace mattergen_grd_detail
{
constexpr uint32_t kZeroTileWords = MATTERGEN_GRD_ZERO_TILE_BYTES / sizeof(uint32_t);

class ZeroOp
{
   public:
    __aicore__ inline ZeroOp(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void InitZero(GM_ADDR out, uint32_t numWords, uint32_t wordsPerCore, uint32_t blockNum)
    {
        numWords_ = numWords;
        wordsPerCore_ = wordsPerCore;
        zeroBlockNum_ = blockNum;
        outGm_.SetGlobalBuffer((__gm__ uint32_t*)out, static_cast<uint64_t>(numWords));
        pipe_->InitBuffer(queue_, 2, MATTERGEN_GRD_ZERO_TILE_BYTES);
    }

    __aicore__ inline void InitFlat(GM_ADDR idEdge, GM_ADDR idSlot, GM_ADDR flat, uint32_t numRows, uint32_t kmax,
                                    uint32_t copyBlockNum, uint32_t rowsPerCore)
    {
        idEdgeGm_.SetGlobalBuffer((__gm__ int64_t*)idEdge, numRows);
        idSlotGm_.SetGlobalBuffer((__gm__ int64_t*)idSlot, numRows);
        flatGm_.SetGlobalBuffer((__gm__ int64_t*)flat, numRows);
        numRows_ = numRows;
        kmax_ = kmax;
        copyBlockNum_ = copyBlockNum;
        rowsPerCore_ = rowsPerCore;
    }

    __aicore__ inline void ProcessZero()
    {
        const uint32_t block = AscendC::GetBlockIdx();
        if (block >= zeroBlockNum_ || numWords_ == 0U)
        {
            return;
        }
        const uint32_t start = block * wordsPerCore_;
        uint32_t end = start + wordsPerCore_;
        if (end < start || end > numWords_)
        {
            end = numWords_;
        }
        for (uint32_t offset = start; offset < end; offset += kZeroTileWords)
        {
            uint32_t count = end - offset;
            if (count > kZeroTileWords)
            {
                count = kZeroTileWords;
            }
            AscendC::LocalTensor<uint32_t> local = queue_.AllocTensor<uint32_t>();
            AscendC::Duplicate(local, static_cast<uint32_t>(0), count);
            queue_.EnQue(local);
            local = queue_.DeQue<uint32_t>();
            AscendC::DataCopyPad(outGm_[offset], local, {1, static_cast<uint16_t>(count * sizeof(uint32_t)), 0, 0});
            queue_.FreeTensor(local);
        }
    }

    __aicore__ inline void ProcessFlat()
    {
        const uint32_t block = AscendC::GetBlockIdx();
        if (block >= copyBlockNum_)
        {
            return;
        }
        const uint32_t first = block * rowsPerCore_;
        uint32_t last = first + rowsPerCore_;
        if (last < first || last > numRows_)
        {
            last = numRows_;
        }
        for (uint32_t row = first; row < last; ++row)
        {
            const int64_t edge = idEdgeGm_.GetValue(row);
            const int64_t slot = idSlotGm_.GetValue(row);
            flatGm_.SetValue(row, edge * static_cast<int64_t>(kmax_) + slot);
        }
    }

   private:
    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> queue_;
    AscendC::GlobalTensor<uint32_t> outGm_;
    AscendC::GlobalTensor<int64_t> idEdgeGm_;
    AscendC::GlobalTensor<int64_t> idSlotGm_;
    AscendC::GlobalTensor<int64_t> flatGm_;
    uint32_t numWords_ = 0U;
    uint32_t wordsPerCore_ = 1U;
    uint32_t zeroBlockNum_ = 1U;
    uint32_t numRows_ = 0U;
    uint32_t kmax_ = 0U;
    uint32_t copyBlockNum_ = 1U;
    uint32_t rowsPerCore_ = 1U;
};

class GatherCopyOp
{
   public:
    __aicore__ inline GatherCopyOp(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR src, GM_ADDR idSrc, GM_ADDR flat, GM_ADDR out, uint32_t numRows,
                                uint32_t numEdges, uint32_t kmax, uint32_t numCols, uint32_t rowsPerCore,
                                uint32_t blockNum)
    {
        numRows_ = numRows;
        numCols_ = numCols;
        rowsPerCore_ = rowsPerCore;
        blockNum_ = blockNum;
        srcGm_.SetGlobalBuffer((__gm__ float*)src, static_cast<uint64_t>(numEdges) * numCols);
        idSrcGm_.SetGlobalBuffer((__gm__ int64_t*)idSrc, numRows);
        flatGm_.SetGlobalBuffer((__gm__ int64_t*)flat, numRows);
        outGm_.SetGlobalBuffer((__gm__ float*)out, static_cast<uint64_t>(numEdges) * kmax * numCols);
        pipe_->InitBuffer(tileBuffer_, MATTERGEN_GRD_COPY_TILE_BYTES);
    }

    __aicore__ inline void Process() { mattergen_device::ProcessRowRuns(*this); }

    __aicore__ inline bool GetRowRange(uint32_t& first, uint32_t& last) const
    {
        const uint32_t block = AscendC::GetBlockIdx();
        if (block >= blockNum_ || numRows_ == 0U)
        {
            return false;
        }
        first = block * rowsPerCore_;
        if (first >= numRows_)
        {
            return false;
        }
        last = first + rowsPerCore_;
        if (last < first || last > numRows_)
        {
            last = numRows_;
        }
        return true;
    }

    __aicore__ inline uint32_t SkipRunPrefix(uint32_t first, uint32_t last)
    {
        uint32_t row = first;
        // A run beginning before this core is completed by its owner. Skipping
        // the prefix prevents duplicate stores and preserves run-level DMA.
        if (first > 0U)
        {
            uint64_t previous = Flat(first - 1U);
            while (row < last)
            {
                const uint64_t current = Flat(row);
                if (current != previous + 1U)
                {
                    break;
                }
                previous = current;
                ++row;
            }
        }
        return row;
    }

    __aicore__ inline uint32_t FindRunEnd(uint32_t firstRow, uint32_t last, uint64_t destination, uint32_t& length)
    {
        uint32_t next = firstRow + 1U;
        while (next < last && Flat(next) == destination + length)
        {
            ++length;
            ++next;
        }
        if (next == last)
        {
            while (next < numRows_ && Flat(next) == destination + length)
            {
                ++length;
                ++next;
            }
        }
        return next;
    }

    __aicore__ inline void ProcessRuns(uint32_t row, uint32_t last)
    {
        while (row < last)
        {
            const uint64_t destination = Flat(row);
            uint32_t length = 1U;
            const uint32_t next = FindRunEnd(row, last, destination, length);
            FlushRun(row, destination, length);
            row = next;
        }
    }

   private:
    __aicore__ inline uint64_t Flat(uint32_t row) { return static_cast<uint64_t>(flatGm_.GetValue(row)); }

    __aicore__ inline void FlushRun(uint32_t firstRow, uint64_t destinationRow, uint32_t length)
    {
        const uint32_t rowBytes = numCols_ * sizeof(float);
        const uint32_t maxRows = MATTERGEN_GRD_COPY_TILE_BYTES / rowBytes;
        AscendC::LocalTensor<float> local = tileBuffer_.Get<float>();
        for (uint32_t base = 0U; base < length; base += maxRows)
        {
            uint32_t rows = length - base;
            if (rows > maxRows)
            {
                rows = maxRows;
            }
            for (uint32_t i = 0U; i < rows; ++i)
            {
                const int64_t source = idSrcGm_.GetValue(firstRow + base + i);
                AscendC::DataCopyPad(local[i * numCols_], srcGm_[static_cast<uint64_t>(source) * numCols_],
                                     {1, static_cast<uint16_t>(rowBytes), 0, 0}, {false, 0, 0, 0});
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(outGm_[(destinationRow + base) * static_cast<uint64_t>(numCols_)], local,
                                 {1, static_cast<uint16_t>(rows * rowBytes), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileBuffer_;
    AscendC::GlobalTensor<float> srcGm_;
    AscendC::GlobalTensor<float> outGm_;
    AscendC::GlobalTensor<int64_t> idSrcGm_;
    AscendC::GlobalTensor<int64_t> flatGm_;
    uint32_t numRows_ = 0U;
    uint32_t numCols_ = 0U;
    uint32_t rowsPerCore_ = 1U;
    uint32_t blockNum_ = 1U;
};
}  // namespace mattergen_grd_detail

#endif  // MATTERGEN_GATHER_RAGGED_DENSE_IMPL_H_
