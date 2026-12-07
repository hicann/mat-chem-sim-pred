// ----------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------

#include "../../common/elementwise_kernel_utils.h"

namespace {
using namespace timeseries_kernel;

class KernelTimesnet2dPeriodFoldAggregate {
public:
    __aicore__ inline KernelTimesnet2dPeriodFoldAggregate() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR amp_weights, GM_ADDR stencil_filter, GM_ADDR out,
        uint32_t totalLength, uint32_t attrParam) {
        scaleFactor = GetTileScale(attrParam, 16U);
        buffers.Init<false>(totalLength, out,
                            TileInputBinding{xInput, x},
                            TileInputBinding{amp_weightsInput, amp_weights},
                            TileInputBinding{stencil_filterInput, stencil_filter});
    }

    __aicore__ inline void Process() {
        ProcessTiles<false>(*this, buffers.Length());
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length) {
        xInput.CopyIn(offset, length);
        amp_weightsInput.CopyIn(offset, length);
        stencil_filterInput.CopyIn(offset, length);
    }

    __aicore__ inline void Compute(uint32_t length) {
        AscendC::LocalTensor<float> aLocal = xInput.Take();
        AscendC::LocalTensor<float> bLocal = amp_weightsInput.Take();
        AscendC::LocalTensor<float> cLocal = stencil_filterInput.Take();
        AscendC::LocalTensor<float> yLocal = buffers.Output();
        AscendC::LocalTensor<float> tmpLocal = buffers.Scratch();
        AscendC::Muls(tmpLocal, bLocal, scaleFactor, length);
        AscendC::Exp(tmpLocal, tmpLocal, length);
        AscendC::Mul(yLocal, aLocal, cLocal, length);
        AscendC::Mul(yLocal, yLocal, tmpLocal, length);
        AscendC::Muls(yLocal, yLocal, scaleFactor, length);
        AscendC::Add(yLocal, yLocal, aLocal, length);
        buffers.Enqueue(yLocal);
        xInput.Release(aLocal);
        amp_weightsInput.Release(bLocal);
        stencil_filterInput.Release(cLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length) {
        buffers.CopyOut(offset, length);
    }

private:
    ElementwiseBuffers buffers;
    TileInput xInput;
    TileInput amp_weightsInput;
    TileInput stencil_filterInput;
    float scaleFactor{0.0625f};
};
} // namespace

extern "C" __global__ __aicore__ void timesnet2d_period_fold_aggregate(
    GM_ADDR x, GM_ADDR amp_weights, GM_ADDR stencil_filter, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelTimesnet2dPeriodFoldAggregate op;
    op.Init(x, amp_weights, stencil_filter, out, tilingData.totalLength, tilingData.attrParam);
    op.Process();
}
