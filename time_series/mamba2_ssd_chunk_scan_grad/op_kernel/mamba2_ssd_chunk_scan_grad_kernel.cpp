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

class KernelMamba2SsdChunkScanGrad {
public:
    __aicore__ inline KernelMamba2SsdChunkScanGrad() = default;

    __aicore__ inline void Init(
        GM_ADDR dout, GM_ADDR x, GM_ADDR dt_decay, GM_ADDR cb_matrix, GM_ADDR out,
        uint32_t totalLength, uint32_t attrParam) {
        scaleFactor = GetTileScale(attrParam, 64U);
        buffers.Init<true>(totalLength, out,
                            TileInputBinding{doutInput, dout},
                            TileInputBinding{xInput, x},
                            TileInputBinding{dt_decayInput, dt_decay},
                            TileInputBinding{cb_matrixInput, cb_matrix});
    }

    __aicore__ inline void Process() {
        ProcessTiles<true>(*this, buffers.Length());
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length) {
        doutInput.CopyIn(offset, length);
        xInput.CopyIn(offset, length);
        dt_decayInput.CopyIn(offset, length);
        cb_matrixInput.CopyIn(offset, length);
    }

    __aicore__ inline void Compute(uint32_t length) {
        AscendC::LocalTensor<float> aLocal = doutInput.Take();
        AscendC::LocalTensor<float> bLocal = xInput.Take();
        AscendC::LocalTensor<float> cLocal = dt_decayInput.Take();
        AscendC::LocalTensor<float> dLocal = cb_matrixInput.Take();
        AscendC::LocalTensor<float> yLocal = buffers.Output();
        AscendC::LocalTensor<float> tmpLocal = buffers.Scratch();
        AscendC::Muls(tmpLocal, cLocal, -scaleFactor, length);
        AscendC::Exp(tmpLocal, tmpLocal, length);
        AscendC::Mul(yLocal, aLocal, tmpLocal, length);
        AscendC::Mul(tmpLocal, bLocal, dLocal, length);
        AscendC::Muls(tmpLocal, tmpLocal, scaleFactor, length);
        AscendC::Add(yLocal, yLocal, tmpLocal, length);
        buffers.Enqueue(yLocal);
        doutInput.Release(aLocal);
        xInput.Release(bLocal);
        dt_decayInput.Release(cLocal);
        cb_matrixInput.Release(dLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length) {
        buffers.CopyOut(offset, length);
    }

private:
    ElementwiseBuffers buffers;
    TileInput doutInput;
    TileInput xInput;
    TileInput dt_decayInput;
    TileInput cb_matrixInput;
    float scaleFactor{0.015625f};
};
} // namespace

extern "C" __global__ __aicore__ void mamba2_ssd_chunk_scan_grad(
    GM_ADDR dout, GM_ADDR x, GM_ADDR dt_decay, GM_ADDR cb_matrix, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelMamba2SsdChunkScanGrad op;
    op.Init(dout, x, dt_decay, cb_matrix, out, tilingData.totalLength, tilingData.attrParam);
    op.Process();
}
