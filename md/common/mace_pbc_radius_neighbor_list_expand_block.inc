/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

__aicore__ inline uint32_t ReadExpandEdgeCount(const __gm__ MacePbcNlKernelTiling* td, GM_ADDR numEdgesTotal)
{
    GlobalTensor<int32_t> totGm;
    totGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numEdgesTotal), 1);
    PbcSync<HardEvent::MTE2_S>();
    uint32_t totalEdges = static_cast<uint32_t>(totGm.GetValue(0));
    if (totalEdges > td->eMax)
    {
        totalEdges = td->eMax;
    }
    return totalEdges;
}

__aicore__ inline void ExpandEdgeBlock(uint32_t blk, uint32_t totalEdges, const __gm__ MacePbcNlKernelTiling* td,
                                       GlobalTensor<int32_t>& sidGm, GlobalTensor<int32_t>& unitGm,
                                       const LocalTensor<int32_t>& shiftL, TBuf<TPosition::VECCALC>& tSid,
                                       TBuf<TPosition::VECCALC>& tOff, TBuf<TPosition::VECCALC>& tU)
{
    const uint32_t base = blk * 512;
    const uint32_t cnt = (totalEdges - base < 512U) ? (totalEdges - base) : 512U;
    PbcSync<HardEvent::MTE3_S>();
    PbcSync<HardEvent::V_S>();
    LocalTensor<int32_t> sidL = tSid.Get<int32_t>();
    LocalTensor<int32_t> offAll = tOff.Get<int32_t>();
    LocalTensor<int32_t> uAll = tU.Get<int32_t>();
    DataCopyPad(sidL, sidGm[base],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                DataCopyPadExtParams<int32_t>(false, 0, 0, 0));
    PbcSync<HardEvent::MTE2_V>();
    Muls(offAll, sidL, 12, cnt);
    PipeBarrier<PIPE_V>();
    Adds(offAll[512], offAll, 4, cnt);
    PipeBarrier<PIPE_V>();
    Adds(offAll[1024], offAll, 8, cnt);
    PipeBarrier<PIPE_V>();
    Gather(uAll, shiftL, offAll.ReinterpretCast<uint32_t>(), 0, cnt);
    PipeBarrier<PIPE_V>();
    Gather(uAll[512], shiftL, offAll[512].ReinterpretCast<uint32_t>(), 0, cnt);
    PipeBarrier<PIPE_V>();
    Gather(uAll[1024], shiftL, offAll[1024].ReinterpretCast<uint32_t>(), 0, cnt);
    PipeBarrier<PIPE_V>();
    PbcSync<HardEvent::V_MTE3>();
    DataCopyPad(unitGm[base], uAll,
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
    DataCopyPad(unitGm[static_cast<uint64_t>(td->eMax) + base], uAll[512],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
    DataCopyPad(unitGm[static_cast<uint64_t>(td->eMax) * 2 + base], uAll[1024],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
    PbcSync<HardEvent::MTE3_V>();
}
