/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/elementwise_kernel_utils.h"

namespace {
using namespace timeseries_kernel;

class KernelFusedRevinPatchUnfoldLinear {
public:
    __aicore__ inline KernelFusedRevinPatchUnfoldLinear() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR patch_weight, GM_ADDR out,
        uint32_t totalLength, uint32_t attrParam) {
        scaleFactor = GetTileScale(attrParam, 64U);
        buffers.Init<true>(totalLength, out,
                            TileInputBinding{xInput, x},
                            TileInputBinding{gammaInput, gamma},
                            TileInputBinding{betaInput, beta},
                            TileInputBinding{patch_weightInput, patch_weight});
    }

    __aicore__ inline void Process() {
        ProcessTiles<true>(*this, buffers.Length());
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length) {
        xInput.CopyIn(offset, length);
        gammaInput.CopyIn(offset, length);
        betaInput.CopyIn(offset, length);
        patch_weightInput.CopyIn(offset, length);
    }

    __aicore__ inline void Compute(uint32_t length) {
        AscendC::LocalTensor<float> aLocal = xInput.Take();
        AscendC::LocalTensor<float> bLocal = gammaInput.Take();
        AscendC::LocalTensor<float> cLocal = betaInput.Take();
        AscendC::LocalTensor<float> dLocal = patch_weightInput.Take();
        AscendC::LocalTensor<float> yLocal = buffers.Output();
        AscendC::LocalTensor<float> tmpLocal = buffers.Scratch();
        AscendC::Sub(tmpLocal, aLocal, cLocal, length);
        AscendC::Mul(tmpLocal, tmpLocal, bLocal, length);
        AscendC::Mul(yLocal, tmpLocal, dLocal, length);
        AscendC::Muls(yLocal, yLocal, scaleFactor, length);
        AscendC::Add(yLocal, yLocal, tmpLocal, length);
        buffers.Enqueue(yLocal);
        xInput.Release(aLocal);
        gammaInput.Release(bLocal);
        betaInput.Release(cLocal);
        patch_weightInput.Release(dLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length) {
        buffers.CopyOut(offset, length);
    }

private:
    ElementwiseBuffers buffers;
    TileInput xInput;
    TileInput gammaInput;
    TileInput betaInput;
    TileInput patch_weightInput;
    float scaleFactor{0.015625f};
};
} // namespace

extern "C" __global__ __aicore__ void fused_revin_patch_unfold_linear(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR patch_weight, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelFusedRevinPatchUnfoldLinear op;
    op.Init(x, gamma, beta, patch_weight, out, tilingData.totalLength, tilingData.attrParam);
    op.Process();
}
