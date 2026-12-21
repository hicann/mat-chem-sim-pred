/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

__aicore__ inline void LoadRowGraphChunk()
{
    const uint32_t rows = rowEnd_ - rowBegin_;
    DataCopyPad(bufGrpChunk_.Get<int32_t>(), grpGm_[rowBegin_],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(rows * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                padIntKeep_);
    PbcSync<HardEvent::MTE2_S>();
}

__aicore__ inline void EmitRowChunks(uint32_t i, int32_t loBase, const LocalTensor<uint32_t>& bmWords, uint32_t& slot,
                                     uint32_t& nStage)
{
    const int32_t rowI = static_cast<int32_t>(i);
    const int32_t loJ = loBase;
    LocalTensor<int32_t> cJ = bufCompactJ_.Get<int32_t>();
    LocalTensor<int32_t> jMap = bufJMap_.Get<int32_t>();
    for (uint32_t base = 0; base < laneTotal_; base += MACE_PBC_NL_GM_CHUNK)
    {
        const uint32_t chunkLanes =
            (laneTotal_ - base < MACE_PBC_NL_GM_CHUNK) ? (laneTotal_ - base) : MACE_PBC_NL_GM_CHUNK;
        const uint32_t sidBase = base / tl_.tileJ;
        uint64_t rJ = 0;
        GatherMask(cJ, jMap, bmWords[base >> 5], true, chunkLanes, GatherMaskParams(1, 1, 0, 0), rJ);
        PipeBarrier<PIPE_V>();
        for (uint32_t e = 0; e < static_cast<uint32_t>(rJ); ++e)
        {
            if (slot + nStage < tl_.eMax)
            {
                const int32_t enc = cJ.GetValue(e);
                const int32_t jLocal = enc & static_cast<int32_t>(tl_.tileJ - 1);
                const int32_t sid = (enc >> tileJShift_) + static_cast<int32_t>(sidBase);
                bufStageS_.Get<int32_t>().SetValue(nStage, rowI);
                bufStageR_.Get<int32_t>().SetValue(nStage, jLocal + loJ);
                bufStageSid_.Get<int32_t>().SetValue(nStage, sid);
            }
            ++nStage;
            if (nStage == MACE_PBC_NL_STAGING_EDGES)
            {
                PbcSync<HardEvent::S_MTE3>();
                FlushEdges(slot, nStage);
                slot += nStage;
                nStage = 0;
            }
        }
    }
}
