/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

__aicore__ inline void LoadRowBatchInputs(uint32_t r0, uint32_t rCount, uint32_t lo, uint32_t rowJBytes,
                                          uint32_t rowPadElems)
{
    if (static_cast<int32_t>(lastGraph_) != static_cast<int32_t>(b_) || lastGraph_ == 0xFFFFFFFFU)
    {
        PbcSync<HardEvent::S_MTE2>();
        DataCopyPad(bufCell_.Get<float>(), cellGm_[static_cast<uint64_t>(b_) * 9],
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(36), static_cast<uint32_t>(0),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padFKeep_);
        lastGraph_ = b_;
    }
    DataCopyPad(bufXi_.Get<float>(), posGm_[static_cast<uint64_t>(r0) * 3],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(rCount * 12),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                padFKeep_);
    LocalTensor<float> jPos = bufJPos_.Get<float>();
    Duplicate(jPos, MACE_PBC_NL_PAD_COORD, tl_.tileJ * 3);
    PipeBarrier<PIPE_V>();
    PbcSync<HardEvent::V_MTE2>();
    DataCopyPad(jPos, posGm_[static_cast<uint64_t>(lo) * 3],
                DataCopyExtParams(static_cast<uint16_t>(1), rowJBytes, 0U, 0U, 0U),
                DataCopyPadExtParams<float>(true, 0, static_cast<uint8_t>(rowPadElems), MACE_PBC_NL_PAD_COORD));
    PbcSync<HardEvent::MTE2_V>();

    LocalTensor<uint32_t> offAll = bufOff_.Get<uint32_t>();
    LocalTensor<float> axisGWx = bufAxisGW_.Get<float>();
    LocalTensor<float> axisGWy = axisGWx[tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<float> axisGWz = axisGWx[2 * tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    for (uint32_t r = 0; r < rCount; ++r)
    {
        Gather(axisGWx[r * tl_.tileJ], jPos, offAll, 0, tl_.tileJ);
        Gather(axisGWy[r * tl_.tileJ], jPos, offAll[tl_.tileJ], 0, tl_.tileJ);
        Gather(axisGWz[r * tl_.tileJ], jPos, offAll[2 * tl_.tileJ], 0, tl_.tileJ);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildRowBatchBase(uint32_t rCount, float* c)
{
    PbcSync<HardEvent::MTE2_S>();
    LocalTensor<float> cellT = bufCell_.Get<float>();
    for (uint32_t k = 0; k < 9; ++k)
    {
        c[k] = cellT.GetValue(k);
    }
    LocalTensor<float> xiT = bufXi_.Get<float>();
    float xiX[MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    float xiY[MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    float xiZ[MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    for (uint32_t r = 0; r < rCount; ++r)
    {
        xiX[r] = xiT.GetValue(r * 3 + 0);
        xiY[r] = xiT.GetValue(r * 3 + 1);
        xiZ[r] = xiT.GetValue(r * 3 + 2);
    }
    PbcSync<HardEvent::S_V>();
    LocalTensor<float> axisB0x = bufAxisB_.Get<float>();
    LocalTensor<float> axisB0y = axisB0x[tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<float> axisB0z = axisB0x[2 * tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    for (uint32_t r = 0; r < rCount; ++r)
    {
        Duplicate(axisB0x[r * tl_.tileJ], xiX[r], tl_.tileJ);
        Duplicate(axisB0y[r * tl_.tileJ], xiY[r], tl_.tileJ);
        Duplicate(axisB0z[r * tl_.tileJ], xiZ[r], tl_.tileJ);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ClearRowBatchBitmap(uint32_t rCount)
{
    LocalTensor<uint8_t> stageBm = bufBitmapStage_.Get<uint8_t>();
    const uint32_t rowBmWords = static_cast<uint32_t>(strideBitmap_) >> 2;
    for (uint32_t r = 0; r < rCount; ++r)
    {
        Duplicate(stageBm[r * strideBitmap_].ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0), rowBmWords);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ComputeShiftDistances(float dispX, float dispY, float dispZ, uint32_t lanes,
                                             const LocalTensor<float>& axisB0x, const LocalTensor<float>& axisB0y,
                                             const LocalTensor<float>& axisB0z, const LocalTensor<float>& axisGWx,
                                             const LocalTensor<float>& axisGWy, const LocalTensor<float>& axisGWz)
{
    LocalTensor<float> diff = bufDiff_.Get<float>();
    LocalTensor<float> prod = bufProd_.Get<float>();
    LocalTensor<float> prod2 = bufProd2_.Get<float>();
    LocalTensor<float> accV = bufAcc_.Get<float>();
    Sub(diff, axisB0x, axisGWx, lanes);
    Adds(diff, diff, -dispX, lanes);
    Mul(prod, diff, diff, lanes);
    Sub(diff, axisB0y, axisGWy, lanes);
    Adds(diff, diff, -dispY, lanes);
    Mul(prod2, diff, diff, lanes);
    Add(accV, prod, prod2, lanes);
    Sub(diff, axisB0z, axisGWz, lanes);
    Adds(diff, diff, -dispZ, lanes);
    Mul(prod, diff, diff, lanes);
    Add(accV, accV, prod, lanes);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void AccumulateShiftRows(uint32_t r0, uint32_t rCount, uint32_t lo, uint32_t rowN, uint32_t rowJp,
                                           uint32_t s, bool isZeroShift, const LocalTensor<uint8_t>& stageBm,
                                           int32_t* accs)
{
    LocalTensor<float> accV = bufAcc_.Get<float>();
    for (uint32_t r = 0; r < rCount; ++r)
    {
        LocalTensor<float> accRow = accV[r * tl_.tileJ];
        LocalTensor<uint8_t> segBm = stageBm[r * strideBitmap_ + s * segBitmapBytes_];
        Compare(segBm, accRow, bufCut_.Get<float>(), CMPMODE::LT, rowJp);
        PipeBarrier<PIPE_V>();
        if (isZeroShift && lo <= (r0 + r) && (r0 + r) < lo + rowN)
        {
            PbcSync<HardEvent::V_S>();
            const uint32_t lane = r0 + r - lo;
            const uint32_t byteIdx = lane >> 3;
            const uint8_t bitMask = static_cast<uint8_t>(~(1u << (lane & 7)));
            uint8_t bm = segBm.GetValue(byteIdx);
            segBm.SetValue(byteIdx, static_cast<uint8_t>(bm & bitMask));
            PbcSync<HardEvent::S_V>();
        }
        uint64_t cnt = 0;
        GatherMask(bufPopcnt_.Get<int32_t>(), bufShifts_.Get<int32_t>(), segBm.ReinterpretCast<uint32_t>(), true, rowJp,
                   GatherMaskParams(1, 1, 0, 0), cnt);
        PipeBarrier<PIPE_V>();
        accs[r] += static_cast<int32_t>(cnt);
    }
}

__aicore__ inline void ProcessRowShifts(uint32_t r0, uint32_t rCount, uint32_t lo, uint32_t rowN, uint32_t rowJp,
                                        uint32_t lanes, const float* c, int32_t* accs)
{
    LocalTensor<int32_t> shiftTab = bufShifts_.Get<int32_t>();
    LocalTensor<float> axisB0x = bufAxisB_.Get<float>();
    LocalTensor<float> axisB0y = axisB0x[tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<float> axisB0z = axisB0x[2 * tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<float> axisGWx = bufAxisGW_.Get<float>();
    LocalTensor<float> axisGWy = axisGWx[tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<float> axisGWz = axisGWx[2 * tl_.tileJ * MACE_PBC_NL_ROWS_PER_BATCH_MAX];
    LocalTensor<uint8_t> stageBm = bufBitmapStage_.Get<uint8_t>();
    for (uint32_t s = 0; s < tl_.numShifts; ++s)
    {
        const int32_t sX = shiftTab.GetValue(s * 3 + 0);
        const int32_t sY = shiftTab.GetValue(s * 3 + 1);
        const int32_t sZ = shiftTab.GetValue(s * 3 + 2);
        const float dispX =
            static_cast<float>(sX) * c[0] + static_cast<float>(sY) * c[3] + static_cast<float>(sZ) * c[6];
        const float dispY =
            static_cast<float>(sX) * c[1] + static_cast<float>(sY) * c[4] + static_cast<float>(sZ) * c[7];
        const float dispZ =
            static_cast<float>(sX) * c[2] + static_cast<float>(sY) * c[5] + static_cast<float>(sZ) * c[8];
        const bool isZeroShift = (sX == 0) && (sY == 0) && (sZ == 0);
        ComputeShiftDistances(dispX, dispY, dispZ, lanes, axisB0x, axisB0y, axisB0z, axisGWx, axisGWy, axisGWz);
        AccumulateShiftRows(r0, rCount, lo, rowN, rowJp, s, isZeroShift, stageBm, accs);
    }
}
