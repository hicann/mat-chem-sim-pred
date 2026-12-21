/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ★ v8 第三段：sid 数组向量展开为 unit_shifts 3 平面（每核 512-lane 块）
#include "mace_pbc_radius_neighbor_list_expand_block.inc"

__aicore__ inline void ExpandEdges(GM_ADDR unitShifts, GM_ADDR numEdgesTotal, GM_ADDR shifts, GM_ADDR sidScratch,
                                   GM_ADDR tiling)
{
    const __gm__ MacePbcNlKernelTiling* td = (__gm__ MacePbcNlKernelTiling*)tiling;
    const uint32_t totalEdges = ReadExpandEdgeCount(td, numEdgesTotal);
    if (totalEdges == 0)
    {
        return;
    }
    GlobalTensor<int32_t> sidGm, unitGm, shiftGm;
    sidGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sidScratch), static_cast<uint64_t>(td->eMax));
    unitGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unitShifts), static_cast<uint64_t>(td->eMax) * 3);
    shiftGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shifts), static_cast<uint64_t>(td->numShifts) * 3);

    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t totalBlocks = (totalEdges + 511) / 512;
    const uint32_t blocksPerCore = (totalBlocks + td->blockNum - 1) / td->blockNum;
    const uint32_t b0 = blocksPerCore * blockIdx;
    const uint32_t b1 = (blocksPerCore * (blockIdx + 1) < totalBlocks) ? blocksPerCore * (blockIdx + 1) : totalBlocks;
    if (b0 >= b1)
    {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> tSid, tOff, tU, tShift;
    pipe.InitBuffer(tSid, 512 * sizeof(int32_t));
    pipe.InitBuffer(tOff, 3 * 512 * sizeof(int32_t));
    pipe.InitBuffer(tU, 3 * 512 * sizeof(int32_t));
    pipe.InitBuffer(tShift, 1024 * 3 * sizeof(int32_t));
    LocalTensor<int32_t> shiftL = tShift.Get<int32_t>();
    DataCopyPad(shiftL, shiftGm,
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(td->numShifts * 12),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                DataCopyPadExtParams<int32_t>(false, 0, 0, 0));
    PbcSync<HardEvent::MTE2_V>();
    for (uint32_t blk = b0; blk < b1; ++blk)
    {
        ExpandEdgeBlock(blk, totalEdges, td, sidGm, unitGm, shiftL, tSid, tOff, tU);
    }
}
