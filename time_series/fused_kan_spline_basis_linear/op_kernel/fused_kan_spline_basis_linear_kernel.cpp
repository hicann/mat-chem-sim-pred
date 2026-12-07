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

class KernelFusedKanSplineBasisLinear {
public:
    __aicore__ inline KernelFusedKanSplineBasisLinear() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR grid, GM_ADDR spline_weight, GM_ADDR out,
        uint32_t totalLength, uint32_t attrParam) {
        scaleFactor = GetTileScale(attrParam, 16U);
        buffers.Init<false>(totalLength, out,
                            TileInputBinding{xInput, x},
                            TileInputBinding{gridInput, grid},
                            TileInputBinding{spline_weightInput, spline_weight});
    }

    __aicore__ inline void Process() {
        ProcessTiles<false>(*this, buffers.Length());
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length) {
        xInput.CopyIn(offset, length);
        gridInput.CopyIn(offset, length);
        spline_weightInput.CopyIn(offset, length);
    }

    __aicore__ inline void Compute(uint32_t length) {
        AscendC::LocalTensor<float> aLocal = xInput.Take();
        AscendC::LocalTensor<float> bLocal = gridInput.Take();
        AscendC::LocalTensor<float> cLocal = spline_weightInput.Take();
        AscendC::LocalTensor<float> yLocal = buffers.Output();
        AscendC::LocalTensor<float> tmpLocal = buffers.Scratch();
        AscendC::Sub(tmpLocal, aLocal, bLocal, length);
        AscendC::Muls(tmpLocal, tmpLocal, scaleFactor, length);
        AscendC::Mul(yLocal, tmpLocal, tmpLocal, length);
        AscendC::Add(yLocal, yLocal, tmpLocal, length);
        AscendC::Mul(yLocal, yLocal, cLocal, length);
        AscendC::Add(yLocal, yLocal, aLocal, length);
        buffers.Enqueue(yLocal);
        xInput.Release(aLocal);
        gridInput.Release(bLocal);
        spline_weightInput.Release(cLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length) {
        buffers.CopyOut(offset, length);
    }

private:
    ElementwiseBuffers buffers;
    TileInput xInput;
    TileInput gridInput;
    TileInput spline_weightInput;
    float scaleFactor{0.0625f};
};
} // namespace

extern "C" __global__ __aicore__ void fused_kan_spline_basis_linear(
    GM_ADDR x, GM_ADDR grid, GM_ADDR spline_weight, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelFusedKanSplineBasisLinear op;
    op.Init(x, grid, spline_weight, out, tilingData.totalLength, tilingData.attrParam);
    op.Process();
}
