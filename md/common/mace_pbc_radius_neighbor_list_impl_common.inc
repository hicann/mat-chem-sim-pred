/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "mace_pbc_radius_neighbor_list_tiling.h"

using namespace AscendC;

// 跨流水线屏障（与 v1 同款）
template <HardEvent EVT>
__aicore__ inline void PbcSync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVT));
    SetFlag<EVT>(id);
    WaitFlag<EVT>(id);
}

__aicore__ inline uint32_t PbcCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

__aicore__ inline uint32_t PbcAlignUp(uint32_t v, uint32_t a) { return PbcCeilDiv(v, a) * a; }

__aicore__ inline uint32_t PbcMax(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

__aicore__ inline uint32_t PbcMin(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

struct PbcTilingCache
{
    uint32_t blockNum;
    uint32_t nTotal;
    uint32_t numGraphs;
    uint32_t hasPtr;
    uint32_t eMax;
    uint32_t maskStrideRow;
    uint32_t numShifts;
    uint32_t tileJ;
    uint32_t rowsPerBatch;
    float cutoffSq;
};

template <typename TilingCache>
__aicore__ inline void PbcLoadPtrAndShifts(GlobalTensor<int32_t>& ptrGm, GlobalTensor<int32_t>& shiftsGm,
                                           TBuf<TPosition::VECCALC>& bufPtr, TBuf<TPosition::VECCALC>& bufShifts,
                                           const DataCopyPadExtParams<int32_t>& padIntKeep, const TilingCache& tl)
{
    if (tl.hasPtr != 0)
    {
        DataCopyPad(bufPtr.Get<int32_t>(), ptrGm,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>((tl.numGraphs + 1) * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padIntKeep);
        PbcSync<HardEvent::MTE2_S>();
    }
    DataCopyPad(bufShifts.Get<int32_t>(), shiftsGm,
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(tl.numShifts * 3 * 4),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                padIntKeep);
    PbcSync<HardEvent::MTE2_S>();
}
