/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_IMPL_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_IMPL_H_

#include "../op_host/mattergen_ragged_dense_scatter_plan.h"
#include "kernel_operator.h"

namespace mattergen_rds_detail
{

class ZeroOp
{
   public:
    __aicore__ inline void InitZero(GM_ADDR out, uint64_t numWords, uint64_t wordsPerCore, uint32_t tailU16,
                                    uint32_t zeroBlocks)
    {
        numWords_ = numWords;
        wordsPerCore_ = wordsPerCore;
        tailU16_ = tailU16;
        zeroBlocks_ = zeroBlocks;
        outAddress_ = out;
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(out), numWords);
        pipe_.InitBuffer(zeroQueue_, 2, kZeroTileBytes);
    }

    __aicore__ inline void InitFlat(GM_ADDR idEdge, GM_ADDR idSlot, GM_ADDR flat, uint32_t numRows, uint32_t kmax,
                                    uint32_t flatBlocks, uint32_t rowsPerCore)
    {
        numRows_ = numRows;
        kmax_ = kmax;
        flatBlocks_ = flatBlocks;
        rowsPerCore_ = rowsPerCore;
        idEdgeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idEdge), numRows);
        idSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idSlot), numRows);
        flatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(flat), numRows);
    }

    __aicore__ inline void ProcessZero()
    {
        constexpr uint32_t tileWords = kZeroTileBytes / sizeof(uint32_t);
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (blockIdx < zeroBlocks_)
        {
            const uint64_t start = static_cast<uint64_t>(blockIdx) * wordsPerCore_;
            const uint64_t end = start + wordsPerCore_ < numWords_ ? start + wordsPerCore_ : numWords_;
            for (uint64_t offset = start; offset < end; offset += tileWords)
            {
                uint32_t count = static_cast<uint32_t>(end - offset);
                count = count < tileWords ? count : tileWords;
                AscendC::LocalTensor<uint32_t> local = zeroQueue_.AllocTensor<uint32_t>();
                AscendC::Duplicate(local, static_cast<uint32_t>(0U), count);
                zeroQueue_.EnQue(local);
                local = zeroQueue_.DeQue<uint32_t>();
                AscendC::DataCopyPad(outGm_[offset], local, {1, static_cast<uint16_t>(count * sizeof(uint32_t)), 0, 0});
                zeroQueue_.FreeTensor(local);
            }
            if (blockIdx == 0U && tailU16_ != 0U)
            {
                AscendC::GlobalTensor<uint16_t> tail;
                tail.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outAddress_ + numWords_ * sizeof(uint32_t)), 1);
                tail.SetValue(0, static_cast<uint16_t>(0U));
            }
        }
    }

    __aicore__ inline void ProcessFlat()
    {
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (blockIdx >= flatBlocks_)
        {
            return;
        }
        const uint32_t begin = blockIdx * rowsPerCore_;
        if (begin >= numRows_)
        {
            return;
        }
        uint32_t end = begin + rowsPerCore_;
        end = end < numRows_ ? end : numRows_;
        for (uint32_t row = begin; row < end; ++row)
        {
            const int64_t edge = idEdgeGm_.GetValue(row);
            const int64_t slot = idSlotGm_.GetValue(row);
            flatGm_.SetValue(row, edge * static_cast<int64_t>(kmax_) + slot);
        }
    }

   private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> zeroQueue_;
    AscendC::GlobalTensor<uint32_t> outGm_;
    AscendC::GlobalTensor<int64_t> idEdgeGm_;
    AscendC::GlobalTensor<int64_t> idSlotGm_;
    AscendC::GlobalTensor<int64_t> flatGm_;
    GM_ADDR outAddress_ = nullptr;
    uint64_t numWords_ = 0U;
    uint64_t wordsPerCore_ = kZeroWordAlignment;
    uint32_t tailU16_ = 0U;
    uint32_t zeroBlocks_ = 1U;
    uint32_t numRows_ = 0U;
    uint32_t kmax_ = 0U;
    uint32_t flatBlocks_ = 1U;
    uint32_t rowsPerCore_ = 1U;
};

}  // namespace mattergen_rds_detail

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_IMPL_H_
