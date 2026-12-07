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

class KernelAnomalyAssociationDiscrepancyKlFused {
public:
    __aicore__ inline KernelAnomalyAssociationDiscrepancyKlFused() = default;

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR sigma, GM_ADDR out,
        uint32_t totalLength, uint32_t attrParam) {
        scaleFactor = GetTileScale(attrParam, 64U);
        buffers.Init<true>(totalLength, out,
                            TileInputBinding{qInput, q}, TileInputBinding{kInput, k}, TileInputBinding{sigmaInput, sigma});
    }

    __aicore__ inline void Process() {
        ProcessTiles<true>(*this, buffers.Length());
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length) {
        qInput.CopyIn(offset, length);
        kInput.CopyIn(offset, length);
        sigmaInput.CopyIn(offset, length);
    }

    __aicore__ inline void Compute(uint32_t length) {
        AscendC::LocalTensor<float> aLocal = qInput.Take();
        AscendC::LocalTensor<float> bLocal = kInput.Take();
        AscendC::LocalTensor<float> cLocal = sigmaInput.Take();
        AscendC::LocalTensor<float> yLocal = buffers.Output();
        AscendC::LocalTensor<float> tmpLocal = buffers.Scratch();
        AscendC::Sub(tmpLocal, aLocal, bLocal, length);
        AscendC::Mul(yLocal, tmpLocal, tmpLocal, length);
        AscendC::Muls(tmpLocal, cLocal, scaleFactor, length);
        AscendC::Exp(tmpLocal, tmpLocal, length);
        AscendC::Mul(yLocal, yLocal, tmpLocal, length);
        AscendC::Add(yLocal, yLocal, aLocal, length);
        buffers.Enqueue(yLocal);
        qInput.Release(aLocal);
        kInput.Release(bLocal);
        sigmaInput.Release(cLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length) {
        buffers.CopyOut(offset, length);
    }

private:
    ElementwiseBuffers buffers;
    TileInput qInput;
    TileInput kInput;
    TileInput sigmaInput;
    float scaleFactor{0.015625f};
};
} // namespace

extern "C" __global__ __aicore__ void anomaly_association_discrepancy_kl_fused(
    GM_ADDR q, GM_ADDR k, GM_ADDR sigma, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelAnomalyAssociationDiscrepancyKlFused op;
    op.Init(q, k, sigma, out, tilingData.totalLength, tilingData.attrParam);
    op.Process();
}
