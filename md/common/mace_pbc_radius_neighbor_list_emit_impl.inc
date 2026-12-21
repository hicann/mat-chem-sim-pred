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
// Kernel B：全核冗余 prefix scan + 行并行段发射（i, j, Sx, Sy, Sz）
// ===========================================================================
class MacePbcNlEmitOp
{
   public:
    __aicore__ inline void Init(GM_ADDR ptr, GM_ADDR shifts, GM_ADDR mask, GM_ADDR rowCounts, GM_ADDR rowGraph,
                                GM_ADDR edgeIndex, GM_ADDR unitShifts, GM_ADDR numEdgesPerGraph, GM_ADDR numEdgesTotal,
                                const __gm__ MacePbcNlKernelTiling* tiling, GM_ADDR sidScratch)
    {
        InitNoSid(ptr, shifts, mask, rowCounts, rowGraph, edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal,
                  tiling);
        sidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sidScratch), static_cast<uint64_t>(tl_.eMax));
    }

    __aicore__ inline void InitNoSid(GM_ADDR ptr, GM_ADDR shifts, GM_ADDR mask, GM_ADDR rowCounts, GM_ADDR rowGraph,
                                     GM_ADDR edgeIndex, GM_ADDR unitShifts, GM_ADDR numEdgesPerGraph,
                                     GM_ADDR numEdgesTotal, const __gm__ MacePbcNlKernelTiling* tiling)
    {
        tl_.blockNum = tiling->blockNum;
        tl_.nTotal = tiling->nTotal;
        tl_.numGraphs = tiling->numGraphs;
        tl_.hasPtr = tiling->hasPtr;
        tl_.eMax = tiling->eMax;
        tl_.maskStrideRow = tiling->maskStrideRow;
        tl_.numShifts = tiling->numShifts;
        tl_.tileJ = tiling->tileJ;
        tl_.cutoffSq = tiling->cutoffSq;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        rowBegin_ = blockIdx * tl_.nTotal / tl_.blockNum;
        rowEnd_ = (blockIdx + 1) * tl_.nTotal / tl_.blockNum;
        isMain_ = (blockIdx == 0);
        scanLen_ = PbcAlignUp(tl_.nTotal + 1, MACE_PBC_NL_CMP_ALIGN_LANES);
        segBitmapBytes_ = tl_.tileJ / 8;
        strideBitmap_ = static_cast<uint64_t>(tl_.numShifts) * segBitmapBytes_;
        tileJShift_ = 0;
        while ((1U << tileJShift_) < tl_.tileJ)
        {
            ++tileJShift_;
        }
        laneTotal_ = tl_.numShifts * tl_.tileJ;

        if (tl_.hasPtr != 0)
        {
            ptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ptr), static_cast<uint64_t>(tl_.numGraphs) + 1);
        }
        shiftsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shifts), static_cast<uint64_t>(tl_.numShifts) * 3);
        bitmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask),
                                  static_cast<uint64_t>(tl_.nTotal) * strideBitmap_);
        cntGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rowCounts), tl_.nTotal);
        grpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rowGraph), tl_.nTotal);
        edgeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(edgeIndex), static_cast<uint64_t>(tl_.eMax) * 2);
        unitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unitShifts), static_cast<uint64_t>(tl_.eMax) * 3);
        numPgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numEdgesPerGraph), tl_.numGraphs);
        numTotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numEdgesTotal), 1);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        PbcLoadPtrAndShifts(ptrGm_, shiftsGm_, bufPtr_, bufShifts_, padIntKeep_, tl_);
        // ★ v10 encMap 复合查找表（jMap/sidMap 合一，掩码扫描减半）：
        //   encMap[e] = (e/tileJ)*tileJ + (e%tileJ)；发射侧 j = enc%tileJ、sid = enc/tileJ
        LocalTensor<int32_t> jMap = bufJMap_.Get<int32_t>();
        const uint32_t segsPerChunk = MACE_PBC_NL_GM_CHUNK / tl_.tileJ;
        for (uint32_t s = 0; s < segsPerChunk; ++s)
        {
            CreateVecIndex(jMap[s * tl_.tileJ], static_cast<int32_t>(s) * static_cast<int32_t>(tl_.tileJ), tl_.tileJ);
        }
        PipeBarrier<PIPE_V>();

        PrefixScan();

        if (isMain_)
        {
            WriteCountOutputs();
        }

        EmitRows();
    }

   private:
    __aicore__ inline void InitBuffers()
    {
        uint32_t kLast = 1;
        while ((kLast << 1) < scanLen_)
        {
            kLast <<= 1;
        }
        scanZ_ = PbcAlignUp(kLast, 8);
        pipe_.InitBuffer(bufScan_, (scanZ_ + scanLen_) * sizeof(int32_t));
        pipe_.InitBuffer(bufShift_, scanLen_ * sizeof(int32_t));
        pipe_.InitBuffer(bufOff_, PbcMax(scanLen_, tl_.numGraphs + 8) * sizeof(int32_t));
        pipe_.InitBuffer(bufPtr_, PbcAlignUp((tl_.hasPtr != 0) ? ((tl_.numGraphs + 1) * sizeof(int32_t)) : 32, 32));
        // ★ perf v3：行位图批读 + GatherMask 分块提取（表/scratch 均 CHUNK 粒度）
        pipe_.InitBuffer(bufBitmapRow_, PbcAlignUp(static_cast<uint32_t>(strideBitmap_), 32));
        pipe_.InitBuffer(bufJMap_, MACE_PBC_NL_GM_CHUNK * sizeof(int32_t));  // v10 encMap
        pipe_.InitBuffer(bufCompactJ_, MACE_PBC_NL_GM_CHUNK * sizeof(int32_t));
        pipe_.InitBuffer(bufCompactS_, MACE_PBC_NL_GM_CHUNK * sizeof(int32_t));
        pipe_.InitBuffer(bufStageS_, MACE_PBC_NL_STAGING_EDGES * sizeof(int32_t));
        pipe_.InitBuffer(bufStageR_, MACE_PBC_NL_STAGING_EDGES * sizeof(int32_t));
        pipe_.InitBuffer(bufStageSid_, MACE_PBC_NL_STAGING_EDGES * sizeof(int32_t));
        pipe_.InitBuffer(bufGrpChunk_, PbcAlignUp(PbcMax(rowEnd_ - rowBegin_, 1) * sizeof(int32_t), 32));
        pipe_.InitBuffer(bufScalarOut_, 32);
        pipe_.InitBuffer(bufShifts_, PbcAlignUp(tl_.numShifts * 3 * sizeof(int32_t), 32));
    }

    // P1：全核冗余 inclusive prefix scan（v1 同款，Gather 保对齐）
    __aicore__ inline void PrefixScan()
    {
        LocalTensor<int32_t> scan = bufScan_.Get<int32_t>();
        LocalTensor<int32_t> scanData = scan[scanZ_];
        LocalTensor<int32_t> shifted = bufShift_.Get<int32_t>();
        LocalTensor<int32_t> off = bufOff_.Get<int32_t>();

        Duplicate(scan, static_cast<int32_t>(0), scanZ_ + 1);
        PipeBarrier<PIPE_V>();
        PbcSync<HardEvent::V_MTE2>();
        DataCopyPad(scanData, cntGm_,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(tl_.nTotal * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padIntKeep_);
        PbcSync<HardEvent::MTE2_V>();

        for (uint32_t k = 1; k < scanLen_; k <<= 1)
        {
            CreateVecIndex(off, 0, scanLen_);
            PipeBarrier<PIPE_V>();
            Muls(off, off, 4, scanLen_);
            PipeBarrier<PIPE_V>();
            Adds(off, off, static_cast<int32_t>((scanZ_ - k) * 4), scanLen_);
            PipeBarrier<PIPE_V>();
            Gather(shifted, scan, off.ReinterpretCast<uint32_t>(), 0, scanLen_);
            PipeBarrier<PIPE_V>();
            Add(scanData, scanData, shifted, scanLen_);
            PipeBarrier<PIPE_V>();
        }

        PbcSync<HardEvent::V_S>();
        const int32_t total = scanData.GetValue(tl_.nTotal - 1);

        PbcSync<HardEvent::V_MTE2>();
        DataCopyPad(off, cntGm_,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(tl_.nTotal * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padIntKeep_);
        PbcSync<HardEvent::MTE2_V>();
        Sub(shifted, scanData, off, tl_.nTotal);
        PipeBarrier<PIPE_V>();
        shifted.SetValue(tl_.nTotal, total);
        PbcSync<HardEvent::V_S>();
    }

    // AIV0：num_edges_per_graph / num_edges_total（v1 同款）
    __aicore__ inline void WriteCountOutputs()
    {
        LocalTensor<int32_t> rowBase = bufShift_.Get<int32_t>();
        LocalTensor<int32_t> eg = bufOff_.Get<int32_t>();
        LocalTensor<int32_t> ptrBuf = bufPtr_.Get<int32_t>();

        for (uint32_t b = 0; b < tl_.numGraphs; ++b)
        {
            int32_t plo = (tl_.hasPtr != 0) ? ptrBuf.GetValue(b) : 0;
            int32_t phi = (tl_.hasPtr != 0) ? ptrBuf.GetValue(b + 1) : static_cast<int32_t>(tl_.nTotal);
            // ★ v9 钳位 3/5（mace_nl_507035_fix F3，507035 根因点）：钳位到 rowBase 的
            //   合法域 [0, nTotal]（容量 scanLen_ = alignUp(nTotal+1,64) ≥ nTotal+1）。
            //   合法 ptr 恒在域内 → 恒等；违约（池全局 ptr 的 phi 可达 ~50k）曾以
            //   rowBase.GetValue(phi) 标量读越界 ~176KB 触发 AIV 标量内部缓冲越界
            //   → vector core exception 507035（sticky、进程致命）。
            plo = (plo < 0) ? 0 : ((plo > static_cast<int32_t>(tl_.nTotal)) ? static_cast<int32_t>(tl_.nTotal) : plo);
            phi = (phi < 0) ? 0 : ((phi > static_cast<int32_t>(tl_.nTotal)) ? static_cast<int32_t>(tl_.nTotal) : phi);
            eg.SetValue(b, rowBase.GetValue(phi) - rowBase.GetValue(plo));
        }
        PbcSync<HardEvent::S_MTE3>();
        DataCopyPad(numPgGm_, eg,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(tl_.numGraphs * 4),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
        bufScalarOut_.Get<int32_t>().SetValue(0, rowBase.GetValue(tl_.nTotal));
        PbcSync<HardEvent::S_MTE3>();
        DataCopyPad(numTotGm_, bufScalarOut_.Get<int32_t>(),
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(4), static_cast<uint32_t>(0),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
    }

    // P2：行并行发射（★ perf v3：GatherMask 全向量化）。
    // 行位图 (S × tileJ bits) 恰是 GatherMask 的 custom-mask 格式（uint32 位 packed），
    // 一次调用完成 nonzero 提取（dst = 命中 lane 索引紧凑序列）：
    //   j = k & (tileJ−1)（And）→ staging R 平面；sid = k >> log2(tileJ)（Shifts）
    //   U 三平面 = Gather(shiftTab, sid*3 + 0/1/2)；stageS = i（Duplicate）
    // 发射的 ~48 万次标量 SetValue（5 值/边）全部消解为每行 ~14 个向量调用。
#include "mace_pbc_radius_neighbor_list_emit_rows.inc"

    __aicore__ inline void EmitRows()
    {
        if (rowBegin_ >= rowEnd_)
        {
            return;
        }
        LoadRowGraphChunk();
        LocalTensor<int32_t> rowBase = bufShift_.Get<int32_t>();
        LocalTensor<int32_t> grpChunk = bufGrpChunk_.Get<int32_t>();
        LocalTensor<int32_t> ptrBuf = bufPtr_.Get<int32_t>();
        uint32_t slot = static_cast<uint32_t>(rowBase.GetValue(rowBegin_));
        uint32_t nStage = 0;
        for (uint32_t i = rowBegin_; i < rowEnd_; ++i)
        {
            const int32_t c = rowBase.GetValue(i + 1) - rowBase.GetValue(i);
            if (c == 0)
            {
                continue;
            }
            const int32_t g = grpChunk.GetValue(i - rowBegin_);
            if (g < 0)
            {
                continue;
            }
            int32_t loBase = (tl_.hasPtr != 0) ? ptrBuf.GetValue(g) : 0;
            loBase = (loBase < 0)
                         ? 0
                         : ((loBase > static_cast<int32_t>(tl_.nTotal)) ? static_cast<int32_t>(tl_.nTotal) : loBase);
            PbcSync<HardEvent::S_MTE2>();
            DataCopyPad(bufBitmapRow_.Get<uint8_t>(), bitmapGm_[static_cast<uint64_t>(i) * strideBitmap_],
                        DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(strideBitmap_),
                                          static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                        padByteKeep_);
            PbcSync<HardEvent::MTE2_V>();
            LocalTensor<uint32_t> bmWords = bufBitmapRow_.Get<uint8_t>().ReinterpretCast<uint32_t>();
            EmitRowChunks(i, loBase, bmWords, slot, nStage);
        }
        PbcSync<HardEvent::V_S>();
        FlushEdges(slot, nStage);
    }

    // 3 平面写（v8：发射只存 i/j/sid；S 分量由合并核第三段 ExpandEdges 向量展开）：
    //   edge_index[i|j] @ [0|eMax]，sid @ sidGm_[slot]
    __aicore__ inline void FlushEdges(uint32_t slot, uint32_t n)
    {
        if (n == 0)
        {
            return;
        }
        const uint32_t valid = (slot + n <= tl_.eMax) ? n : ((tl_.eMax > slot) ? (tl_.eMax - slot) : 0);
        if (valid != 0)
        {
            PbcSync<HardEvent::S_MTE3>();
            DataCopyPad(
                edgeGm_[slot], bufStageS_.Get<int32_t>(),
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(valid * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
            DataCopyPad(
                edgeGm_[static_cast<uint64_t>(tl_.eMax) + slot], bufStageR_.Get<int32_t>(),
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(valid * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
            DataCopyPad(
                sidGm_[slot], bufStageSid_.Get<int32_t>(),
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(valid * 4), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)));
            PbcSync<HardEvent::MTE3_S>();
        }
    }

    TPipe pipe_;
    PbcTilingCache tl_;
    uint32_t scanLen_;
    uint32_t scanZ_;
    uint32_t rowBegin_;
    uint32_t rowEnd_;
    uint32_t segBitmapBytes_;  // 每段位图字节数（tileJ/8，无段间 pad）
    uint32_t tileJShift_;      // log2(tileJ)（发射解码 k >> tileJShift_）
    uint32_t laneTotal_;       // S × tileJ（GatherMask 源元素总数）
    uint64_t strideBitmap_;    // 行总位图跨度（字节）
    bool isMain_;

    GlobalTensor<int32_t> ptrGm_;
    GlobalTensor<int32_t> shiftsGm_;
    GlobalTensor<uint8_t> bitmapGm_;
    GlobalTensor<int32_t> cntGm_;
    GlobalTensor<int32_t> grpGm_;
    GlobalTensor<int32_t> edgeGm_;
    GlobalTensor<int32_t> unitGm_;
    GlobalTensor<int32_t> sidGm_;
    GlobalTensor<int32_t> numPgGm_;
    GlobalTensor<int32_t> numTotGm_;

    TBuf<TPosition::VECCALC> bufScan_;
    TBuf<TPosition::VECCALC> bufShift_;
    TBuf<TPosition::VECCALC> bufOff_;
    TBuf<TPosition::VECCALC> bufPtr_;
    TBuf<TPosition::VECCALC> bufBitmapRow_;
    TBuf<TPosition::VECCALC> bufJMap_;  // v10 encMap
    TBuf<TPosition::VECCALC> bufCompactJ_;
    TBuf<TPosition::VECCALC> bufCompactS_;
    TBuf<TPosition::VECCALC> bufStageS_;
    TBuf<TPosition::VECCALC> bufStageR_;
    TBuf<TPosition::VECCALC> bufStageSid_;
    TBuf<TPosition::VECCALC> bufGrpChunk_;
    TBuf<TPosition::VECCALC> bufScalarOut_;
    TBuf<TPosition::VECCALC> bufShifts_;

    DataCopyPadExtParams<int32_t> padIntKeep_{false, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> padByteKeep_{false, 0, 0, 0};
    DataCopyPadExtParams<half> padHalfKeep_{false, 0, 0, static_cast<half>(0)};
};
