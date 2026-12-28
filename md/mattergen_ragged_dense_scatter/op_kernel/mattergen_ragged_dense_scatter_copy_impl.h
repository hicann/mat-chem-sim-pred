/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_COPY_IMPL_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_COPY_IMPL_H_

#include "../../common/mattergen_device_run_utils.h"
#include "../op_host/mattergen_ragged_dense_scatter_plan.h"
#include "kernel_operator.h"

namespace mattergen_rds_detail
{

template <typename T>
class CopyOp
{
   public:
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR idEdge, GM_ADDR idSlot, GM_ADDR flat, GM_ADDR out,
                                uint32_t numRows, uint64_t outputRows, uint32_t kmax, uint32_t numCols,
                                uint32_t rowsPerCore, bool useFlat)
    {
        numRows_ = numRows;
        outputRows_ = outputRows;
        kmax_ = kmax;
        numCols_ = numCols;
        rowsPerCore_ = rowsPerCore;
        useFlat_ = useFlat;
        srcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), static_cast<uint64_t>(numRows) * numCols);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out), outputRows * numCols);
        if (useFlat_)
        {
            flatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(flat), numRows);
        }
        else
        {
            idEdgeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idEdge), numRows);
            idSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idSlot), numRows);
        }
        pipe_.InitBuffer(tileBuffer_, kCopyTileBytes);
    }

    __aicore__ inline void Process() { mattergen_device::ProcessRowRuns(*this); }

    __aicore__ inline bool GetRowRange(uint32_t& first, uint32_t& last) const
    {
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        first = blockIdx * rowsPerCore_;
        if (first >= numRows_)
        {
            return false;
        }
        last = first + rowsPerCore_;
        last = last < numRows_ ? last : numRows_;
        return true;
    }

    __aicore__ inline bool IsRunSuccessor(uint32_t row, uint64_t expected, uint64_t& current)
    {
        return Flat(row, current) && current == expected;
    }

    __aicore__ inline uint32_t SkipRunPrefix(uint32_t first, uint32_t last)
    {
        uint32_t row = first;
        // The previous core owns and extends a run crossing its row boundary.
        if (first > 0U)
        {
            uint64_t previous = 0U;
            const bool previousValid = Flat(first - 1U, previous);
            while (row < last)
            {
                uint64_t current = 0U;
                if (!previousValid || !IsRunSuccessor(row, previous + 1U, current))
                {
                    break;
                }
                previous = current;
                ++row;
            }
        }
        return row;
    }

    __aicore__ inline uint32_t ExtendRun(uint32_t row, uint32_t end, uint64_t destination, uint32_t& length)
    {
        while (row < end)
        {
            uint64_t current = 0U;
            if (!IsRunSuccessor(row, destination + length, current))
            {
                break;
            }
            ++length;
            ++row;
        }
        return row;
    }

    __aicore__ inline uint32_t FindRunEnd(uint32_t firstRow, uint32_t last, uint64_t destination, uint32_t& length)
    {
        uint32_t next = ExtendRun(firstRow + 1U, last, destination, length);
        if (next == last)
        {
            // Extend the trailing run so no continuous destination run is split.
            next = ExtendRun(next, numRows_, destination, length);
        }
        return next;
    }

    __aicore__ inline void ProcessRuns(uint32_t row, uint32_t last)
    {
        while (row < last)
        {
            uint64_t destination = 0U;
            if (!Flat(row, destination))
            {
                ++row;
                continue;
            }
            uint32_t length = 1U;
            const uint32_t next = FindRunEnd(row, last, destination, length);
            FlushRun(row, destination, length);
            row = next;
        }
    }

   private:
    __aicore__ inline bool Flat(uint32_t row, uint64_t& destination)
    {
        const int64_t value = useFlat_
                                  ? flatGm_.GetValue(row)
                                  : idEdgeGm_.GetValue(row) * static_cast<int64_t>(kmax_) + idSlotGm_.GetValue(row);
        if (value < 0 || static_cast<uint64_t>(value) >= outputRows_)
        {
            return false;
        }
        destination = static_cast<uint64_t>(value);
        return true;
    }

    __aicore__ inline void FlushRun(uint32_t srcRow, uint64_t dstRow, uint32_t length)
    {
        const uint64_t bytes = static_cast<uint64_t>(length) * numCols_ * sizeof(T);
        const uint64_t srcElement = static_cast<uint64_t>(srcRow) * numCols_;
        const uint64_t dstElement = dstRow * numCols_;
        for (uint64_t offset = 0U; offset < bytes; offset += kCopyTileBytes)
        {
            uint64_t chunk = bytes - offset;
            chunk = chunk < kCopyTileBytes ? chunk : kCopyTileBytes;
            const uint64_t elementOffset = offset / sizeof(T);
            AscendC::LocalTensor<T> local = tileBuffer_.Get<T>();
            AscendC::DataCopyPad(local, srcGm_[srcElement + elementOffset], {1, static_cast<uint16_t>(chunk), 0, 0},
                                 {false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(outGm_[dstElement + elementOffset], local, {1, static_cast<uint16_t>(chunk), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileBuffer_;
    AscendC::GlobalTensor<T> srcGm_;
    AscendC::GlobalTensor<T> outGm_;
    AscendC::GlobalTensor<int64_t> idEdgeGm_;
    AscendC::GlobalTensor<int64_t> idSlotGm_;
    AscendC::GlobalTensor<int64_t> flatGm_;
    uint32_t numRows_ = 0U;
    uint64_t outputRows_ = 0U;
    uint32_t kmax_ = 0U;
    uint32_t numCols_ = 0U;
    uint32_t rowsPerCore_ = 1U;
    bool useFlat_ = false;
};

__aicore__ inline void RunCopy(uint32_t dtype, GM_ADDR src, GM_ADDR idEdge, GM_ADDR idSlot, GM_ADDR flat, GM_ADDR out,
                               uint32_t numRows, uint64_t outputRows, uint32_t kmax, uint32_t numCols,
                               uint32_t rowsPerCore, bool useFlat)
{
    if (dtype == kDtypeFloat32)
    {
        CopyOp<float> op;
        op.Init(src, idEdge, idSlot, flat, out, numRows, outputRows, kmax, numCols, rowsPerCore, useFlat);
        op.Process();
    }
    else if (dtype == kDtypeFloat16)
    {
        CopyOp<half> op;
        op.Init(src, idEdge, idSlot, flat, out, numRows, outputRows, kmax, numCols, rowsPerCore, useFlat);
        op.Process();
    }
    else if (dtype == kDtypeBFloat16)
    {
        CopyOp<bfloat16_t> op;
        op.Init(src, idEdge, idSlot, flat, out, numRows, outputRows, kmax, numCols, rowsPerCore, useFlat);
        op.Process();
    }
}

}  // namespace mattergen_rds_detail

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_COPY_IMPL_H_
