/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ===========================================================================
// Kernel A：PBC 判定 + mask + 行计数 + 行→图映射
// ===========================================================================
class MacePbcNlMaskOp
{
   public:
    __aicore__ inline void Init(GM_ADDR positions, GM_ADDR ptr, GM_ADDR cell, GM_ADDR shifts, GM_ADDR mask,
                                GM_ADDR rowCounts, GM_ADDR rowGraph, const __gm__ MacePbcNlKernelTiling* tiling)
    {
        tl_.blockNum = tiling->blockNum;
        tl_.nTotal = tiling->nTotal;
        tl_.numGraphs = tiling->numGraphs;
        tl_.hasPtr = tiling->hasPtr;
        tl_.eMax = tiling->eMax;
        tl_.maskStrideRow = tiling->maskStrideRow;
        tl_.numShifts = tiling->numShifts;
        tl_.tileJ = tiling->tileJ;
        tl_.rowsPerBatch = tiling->rowsPerBatch;
        tl_.cutoffSq = tiling->cutoffSq;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        rowBegin_ = blockIdx * tl_.nTotal / tl_.blockNum;
        rowEnd_ = (blockIdx + 1) * tl_.nTotal / tl_.blockNum;
        stageCap_ = PbcAlignUp(PbcMax(rowEnd_ - rowBegin_, 1) * sizeof(int32_t), 32) / sizeof(int32_t);

        // ★ perf v3：位图段宽 = tileJ/8（≥32B，无段间 pad）——行位图连续，
        //   lane k = s*tileJ + j 与 bit 一一对应（GatherMask custom-mask 格式）
        segBitmapBytes_ = tl_.tileJ / 8;
        strideBitmap_ = static_cast<uint64_t>(tl_.numShifts) * segBitmapBytes_;

        posGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(positions), static_cast<uint64_t>(tl_.nTotal) * 3);
        if (tl_.hasPtr != 0)
        {
            ptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ptr), static_cast<uint64_t>(tl_.numGraphs) + 1);
        }
        cellGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cell), static_cast<uint64_t>(tl_.numGraphs) * 9);
        shiftsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shifts), static_cast<uint64_t>(tl_.numShifts) * 3);
        bitmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask),
                                  static_cast<uint64_t>(tl_.nTotal) * strideBitmap_);
        cntGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rowCounts), tl_.nTotal);
        grpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rowGraph), tl_.nTotal);

        InitBuffers();

        const float cutoffSq = tl_.cutoffSq;
        const uint32_t tileJ = tl_.tileJ;
        Duplicate(bufCut_.Get<float>(), cutoffSq, tileJ);
        PipeBarrier<PIPE_V>();
        Duplicate(bufOnesHalf_.Get<half>(), static_cast<half>(1.0f), tileJ);
        PipeBarrier<PIPE_V>();
        BuildDeinterleaveOffsets();
    }

    __aicore__ inline void Process()
    {
        if (rowBegin_ >= rowEnd_)
        {
            return;
        }
        PbcLoadPtrAndShifts(ptrGm_, shiftsGm_, bufPtr_, bufShifts_, padIntKeep_, tl_);
        stageCnt_ = 0;
        stageBase_ = rowBegin_;
        uint32_t i = rowBegin_;
        while (i < rowEnd_)
        {
            ProcessOneBatch(i);
        }
        if (stageCnt_ != 0)
        {
            FlushStages();
        }
    }

   private:
    __aicore__ inline void ResolveRowBatch(uint32_t i, int32_t& graph, uint32_t& lo, uint32_t& hi)
    {
        graph = (tl_.hasPtr != 0) ? MACE_PBC_NL_NO_GRAPH : 0;
        lo = 0;
        hi = tl_.nTotal;
        if (tl_.hasPtr == 0) return;
        LocalTensor<int32_t> ptrBuf = bufPtr_.Get<int32_t>();
        while (b_ + 1 < tl_.numGraphs && i >= static_cast<uint32_t>(ptrBuf.GetValue(b_ + 1)))
        {
            ++b_;
        }
        const int32_t plo = ptrBuf.GetValue(b_);
        const int32_t phi = ptrBuf.GetValue(b_ + 1);
        if (i >= static_cast<uint32_t>(plo) && i < static_cast<uint32_t>(phi))
        {
            graph = static_cast<int32_t>(b_);
            lo = static_cast<uint32_t>(plo);
            hi = static_cast<uint32_t>(phi);
            if (hi > tl_.nTotal)
            {
                hi = tl_.nTotal;
            }
        }
    }

    __aicore__ inline void ProcessOneBatch(uint32_t& i)
    {
        int32_t graph = 0;
        uint32_t lo = 0;
        uint32_t hi = 0;
        ResolveRowBatch(i, graph, lo, hi);
        const uint32_t rCount = PbcMin(PbcMin(tl_.rowsPerBatch, hi - i), rowEnd_ - i);
        if (graph == MACE_PBC_NL_NO_GRAPH)
        {
            for (uint32_t r = 0; r < rCount; ++r)
            {
                StageRow(0, MACE_PBC_NL_NO_GRAPH);
            }
            i += rCount;
            return;
        }
        if (stageCnt_ + rCount > stageCap_)
        {
            FlushStages();
        }
        int32_t accs[MACE_PBC_NL_ROWS_PER_BATCH_MAX] = {0};
        ProcessRowBatch(i, rCount, lo, hi - lo, accs);
        for (uint32_t r = 0; r < rCount; ++r)
        {
            StageRow(accs[r], graph);
        }
        i += rCount;
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t tileJ = tl_.tileJ;
        const uint32_t lanes = MACE_PBC_NL_ROWS_PER_BATCH_MAX * tileJ;  // buffer 上界（按 MAX 分配）
        pipe_.InitBuffer(bufJPos_, tileJ * 3 * sizeof(float));
        pipe_.InitBuffer(bufOff_, 3 * tileJ * sizeof(uint32_t));
        pipe_.InitBuffer(bufAxisB_, 3 * lanes * sizeof(float));   // axisB0 (ROWS, tileJ) ×3
        pipe_.InitBuffer(bufAxisGW_, 3 * lanes * sizeof(float));  // axisGWide 同形
        pipe_.InitBuffer(bufAxisG_, 3 * tileJ * sizeof(float));
        pipe_.InitBuffer(bufDiff_, lanes * sizeof(float));
        pipe_.InitBuffer(bufProd_, lanes * sizeof(float));
        pipe_.InitBuffer(bufProd2_, lanes * sizeof(float));
        pipe_.InitBuffer(bufAcc_, lanes * sizeof(float));
        pipe_.InitBuffer(bufCut_, tileJ * sizeof(float));
        pipe_.InitBuffer(bufBitmapStage_,
                         PbcAlignUp(static_cast<uint32_t>(strideBitmap_) * MACE_PBC_NL_ROWS_PER_BATCH_MAX, 32));

        pipe_.InitBuffer(bufMaskHalf_, tileJ * sizeof(half));
        pipe_.InitBuffer(bufOnesHalf_, tileJ * sizeof(half));
        pipe_.InitBuffer(bufSelTmp_, 8192);  // A2 Select 模式 1/2 强制预留（v1 教训）
        pipe_.InitBuffer(bufRedDst_, 64);
        pipe_.InitBuffer(bufRedTmp_, 256);
        pipe_.InitBuffer(bufXi_, 64);    // 行批坐标 ROWS×12B ≤ 96B
        pipe_.InitBuffer(bufCell_, 64);  // 该图 cell 3×3 = 36B
        pipe_.InitBuffer(bufCntStage_, stageCap_ * sizeof(int32_t));
        pipe_.InitBuffer(bufGrpStage_, stageCap_ * sizeof(int32_t));
        pipe_.InitBuffer(bufPtr_, PbcAlignUp((tl_.hasPtr != 0) ? ((tl_.numGraphs + 1) * sizeof(int32_t)) : 32, 32));
        pipe_.InitBuffer(bufShifts_, PbcAlignUp(tl_.numShifts * 3 * sizeof(int32_t), 32));
        pipe_.InitBuffer(bufPopcnt_, MACE_PBC_NL_MAX_VEC_LANES * sizeof(int32_t));  // v11
    }

    // (N,3) 去交错偏移（v1 §5.2 同款，tileJ 动态）
    __aicore__ inline void BuildDeinterleaveOffsets()
    {
        const uint32_t tileJ = tl_.tileJ;
        LocalTensor<int32_t> offAll = bufOff_.Get<int32_t>();
        CreateVecIndex(offAll, 0, tileJ);
        PipeBarrier<PIPE_V>();
        Muls(offAll, offAll, 12, tileJ);
        PipeBarrier<PIPE_V>();
        Adds(offAll[tileJ], offAll, 4, tileJ);
        PipeBarrier<PIPE_V>();
        Adds(offAll[2 * tileJ], offAll, 8, tileJ);
        PipeBarrier<PIPE_V>();
    }

    // ★ perf v4.1：行批处理（8 行同图合并，一次 ROWS×tileJ-lane 算术；
    //    行批 staging 越界已在 Process 侧以批前 flush 修复）
#include "mace_pbc_radius_neighbor_list_mask_batch.inc"

    __aicore__ inline void ProcessRowBatch(uint32_t r0, uint32_t rCount, uint32_t lo, uint32_t graphN, int32_t* accs)
    {
        const uint32_t tileJ = tl_.tileJ;
        const uint32_t lanes = rCount * tileJ;
        const uint32_t rowN = PbcMin(graphN, tl_.tileJ);
        const uint32_t rowJp = PbcAlignUp(rowN, MACE_PBC_NL_CMP_ALIGN_LANES);
        const uint32_t rowJBytes = rowN * 12;
        const uint32_t rowPadElems = (PbcAlignUp(rowJBytes, 32) - rowJBytes) / sizeof(float);
        LoadRowBatchInputs(r0, rCount, lo, rowJBytes, rowPadElems);

        float c[9];
        BuildRowBatchBase(rCount, c);
        ClearRowBatchBitmap(rCount);
        ProcessRowShifts(r0, rCount, lo, rowN, rowJp, lanes, c, accs);

        PbcSync<HardEvent::S_MTE3>();
        LocalTensor<uint8_t> stageBm = bufBitmapStage_.Get<uint8_t>();
        DataCopyPad(bitmapGm_[static_cast<uint64_t>(r0) * strideBitmap_], stageBm,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(strideBitmap_ * rCount),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
        PbcSync<HardEvent::MTE3_S>();
    }

    __aicore__ inline void StageRow(int32_t count, int32_t graph)
    {
        bufCntStage_.Get<int32_t>().SetValue(stageCnt_, count);
        bufGrpStage_.Get<int32_t>().SetValue(stageCnt_, graph);
        ++stageCnt_;
    }

    __aicore__ inline void FlushStages()
    {
        PbcSync<HardEvent::S_MTE3>();
        DataCopyPad(cntGm_[stageBase_], bufCntStage_.Get<int32_t>(),
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(stageCnt_ * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
        DataCopyPad(grpGm_[stageBase_], bufGrpStage_.Get<int32_t>(),
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(stageCnt_ * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
        PbcSync<HardEvent::MTE3_S>();
        stageBase_ += stageCnt_;
        stageCnt_ = 0;
    }

    TPipe pipe_;
    PbcTilingCache tl_;
    uint32_t rowBegin_;
    uint32_t rowEnd_;
    uint32_t stageCnt_;
    uint32_t stageBase_;
    uint32_t stageCap_;
    uint32_t b_ = 0;                    // ptr 单调游走游标
    uint32_t lastGraph_ = 0xFFFFFFFFU;  // cell 缓存图号（无效值）
    uint32_t segBitmapBytes_;           // 每段位图字节数（alignUp(tileJ/8, 32)）
    uint64_t strideBitmap_;             // 行总位图跨度（字节）

    GlobalTensor<float> posGm_;
    GlobalTensor<int32_t> ptrGm_;
    GlobalTensor<float> cellGm_;
    GlobalTensor<int32_t> shiftsGm_;
    GlobalTensor<uint8_t> bitmapGm_;
    GlobalTensor<int32_t> cntGm_;
    GlobalTensor<int32_t> grpGm_;

    TBuf<TPosition::VECCALC> bufJPos_;
    TBuf<TPosition::VECCALC> bufOff_;
    TBuf<TPosition::VECCALC> bufAxisB_;
    TBuf<TPosition::VECCALC> bufAxisGW_;
    TBuf<TPosition::VECCALC> bufAxisG_;
    TBuf<TPosition::VECCALC> bufDiff_;
    TBuf<TPosition::VECCALC> bufProd_;
    TBuf<TPosition::VECCALC> bufProd2_;
    TBuf<TPosition::VECCALC> bufAcc_;
    TBuf<TPosition::VECCALC> bufCut_;
    TBuf<TPosition::VECCALC> bufBitmapStage_;

    TBuf<TPosition::VECCALC> bufMaskHalf_;
    TBuf<TPosition::VECCALC> bufOnesHalf_;
    TBuf<TPosition::VECCALC> bufSelTmp_;
    TBuf<TPosition::VECCALC> bufRedDst_;
    TBuf<TPosition::VECCALC> bufRedTmp_;
    TBuf<TPosition::VECCALC> bufXi_;
    TBuf<TPosition::VECCALC> bufCell_;
    TBuf<TPosition::VECCALC> bufCntStage_;
    TBuf<TPosition::VECCALC> bufGrpStage_;
    TBuf<TPosition::VECCALC> bufPtr_;
    TBuf<TPosition::VECCALC> bufShifts_;
    TBuf<TPosition::VECCALC> bufPopcnt_;  // v11: GatherMask popcount dst

    DataCopyPadExtParams<float> padFKeep_{false, 0, 0, 0.0f};
    DataCopyPadExtParams<int32_t> padIntKeep_{false, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> padByteKeep_{false, 0, 0, 0};
};
