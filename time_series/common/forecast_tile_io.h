/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"

namespace forecast_tile {
using namespace AscendC;

__aicore__ inline void LoadRow(
    const LocalTensor<float>& dst, const GlobalTensor<float>& src,
    uint64_t offset, uint32_t elements)
{
    DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(dst, src[offset], params, pad);
}

__aicore__ inline void StoreRow(
    const GlobalTensor<float>& dst, uint64_t offset,
    const LocalTensor<float>& src, uint32_t elements)
{
    DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(dst[offset], src, params);
}

class BatchTiles {
public:
    __aicore__ inline BatchTiles(uint32_t rows, uint32_t width)
        : rows_(rows), width_(width), tile_(GetBlockIdx()), blocks_(GetBlockNum()) {}

    __aicore__ inline bool Next(uint32_t& start, uint32_t& count)
    {
        if (blocks_ == 0U || tile_ >= (rows_ + width_ - 1U) / width_) {
            return false;
        }
        start = tile_ * width_;
        const uint32_t remaining = rows_ - start;
        count = remaining < width_ ? remaining : width_;
        tile_ += blocks_;
        return true;
    }

private:
    uint32_t rows_, width_, tile_, blocks_;
};
}  // namespace forecast_tile
