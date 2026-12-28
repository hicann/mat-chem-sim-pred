/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_LOWNODE32_H
#define KUNIT_ME_AIV_LOWNODE32_H

#include "kunit_me_vec_mat.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeLowNode32Aiv {
public:
    __aicore__ inline void Run(
        const MeExecArgs& args, int32_t eLo, int32_t eHi, int32_t maxLen, int32_t vid, int32_t gAiv)
    {
        InitBuffers();
        int32_t eCnt = eHi - eLo;
        int32_t eCnt0 = MeSafeDivI32(args.numEdges >> 3, gAiv) << 3;
        int32_t globalMaxE = MeSafeDivI32((args.numEdges >> 3) + gAiv - 1, gAiv) << 3;
        bool fastHandoff = (gAiv * args.numNodes <= 128) && (gAiv * args.numNodes <= eCnt0) &&
                           (eCnt0 >= 128) && (globalMaxE <= 512);
        bool uniDst = false;
        int32_t d0 = 0;
        PreloadAndProject(args, eLo, eCnt, uniDst, d0);
        int32_t holdLen = StreamTiles(args, eLo, eCnt, maxLen, vid, fastHandoff, uniDst, d0);
        if (fastHandoff) {
            RunFastHandoff(args, eCnt, vid, gAiv, uniDst, d0, holdLen);
            return;
        }
        RunStandardReduce(args, vid);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbNode_, 2048);
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbWT_, 8192);
        pipe_.InitBuffer(tbTrOff_, 4096);
        pipe_.InitBuffer(tbPs_, 2048);
        pipe_.InitBuffer(tbPd_, 2048);
        pipe_.InitBuffer(tbAcc_, 2048);
        pipe_.InitBuffer(tbTot_, 2048);
        pipe_.InitBuffer(tbOut_, 2048);
        pipe_.InitBuffer(tbSrc_, 2560);
        pipe_.InitBuffer(tbDst_, 2560);
        pipe_.InitBuffer(tbTile_, 16384);
        pipe_.InitBuffer(tbScr0_, 16384);
        pipe_.InitBuffer(tbScr1_, 16384);
        pipe_.InitBuffer(tbProd_, 65536);
        pNode_ = (__ubuf__ float*)tbNode_.Get<float>().GetPhyAddr();
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pWT_ = (__ubuf__ float*)tbWT_.Get<float>().GetPhyAddr();
        pTrOff_ = (__ubuf__ uint32_t*)tbTrOff_.Get<uint32_t>().GetPhyAddr();
        pPs_ = (__ubuf__ float*)tbPs_.Get<float>().GetPhyAddr();
        pPd_ = (__ubuf__ float*)tbPd_.Get<float>().GetPhyAddr();
        pAcc_ = (__ubuf__ float*)tbAcc_.Get<float>().GetPhyAddr();
        pTot_ = (__ubuf__ float*)tbTot_.Get<float>().GetPhyAddr();
        pOut_ = (__ubuf__ float*)tbOut_.Get<float>().GetPhyAddr();
        pSrc_ = (__ubuf__ int32_t*)tbSrc_.Get<int32_t>().GetPhyAddr();
        pDst_ = (__ubuf__ int32_t*)tbDst_.Get<int32_t>().GetPhyAddr();
        pTile_ = (__ubuf__ float*)tbTile_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
        pProd_ = (__ubuf__ float*)tbProd_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) void ScaleSrcIndices(int32_t eCnt)
    {
        if (eCnt <= 0) {
            return;
        }
        uint8_t rIdx = static_cast<uint8_t>((eCnt + 63) >> 6);
        float scale128 = 128.0f;
        MeDma::MaskAll();
        vconv_s322f32(pScr0_, pSrc_, rIdx, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(pScr0_, pScr0_, scale128, rIdx, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(pSrc_, pScr0_, rIdx, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) void PreloadAndProject(
        const MeExecArgs& args, int32_t eLo, int32_t eCnt, bool& uniDst, int32_t& d0)
    {
        MeDma::Fetch(pNode_, (__gm__ const float*)args.gmNode, static_cast<uint16_t>(args.numNodes * 4));
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, 4);
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWe, 256);
        if (eCnt > 0) {
            MeDma::Fetch(pSrc_, (__gm__ const int32_t*)args.gmEi + eLo, static_cast<uint16_t>(eCnt >> 3));
            MeDma::Fetch(pDst_, (__gm__ const int32_t*)args.gmEi + args.numEdges + eLo,
                         static_cast<uint16_t>(eCnt >> 3));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        float zeroVal = 0.0f;
        MeDma::MaskAll();
        vector_dup(pAcc_, zeroVal, static_cast<uint8_t>((args.numNodes + 1) >> 1), 1, 1, 8, 8);
        MeFastMat::BuildTrOffsets(pTrOff_, pScr0_, 32);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        MeFastMat::TransposeSquare(pWT_, pProd_, pTrOff_, 32);
        MeFastMat::TransposeSquare(pWT_ + 1024, pProd_ + 1024, pTrOff_, 32);
        pipe_barrier(PIPE_V);
        MeFastMat::MatMul32(pPs_, pNode_, pWT_, nullptr, nullptr, pScr0_, pScr1_, pProd_, args.numNodes, false);
        MeFastMat::MatMul32(pPd_, pNode_, pWT_ + 1024, nullptr, nullptr, pScr0_, pScr1_, pProd_, args.numNodes, false);
        MeDma::MaskLow(32);
        vadd(pPd_, pPd_, pBe_, static_cast<uint8_t>(args.numNodes), 1, 1, 1, 4, 4, 0);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        uniDst = MeDetectUniDst(pDst_, eCnt, d0);
        if (uniDst) {
            MeDma::MaskLow(32);
            vadd(pPs_, pPs_, pPd_ + d0 * 32, static_cast<uint8_t>(args.numNodes), 1, 1, 1, 4, 4, 0);
            pipe_barrier(PIPE_V);
        }
        ScaleSrcIndices(eCnt);
    }

    __aicore__ __attribute__((always_inline)) void AccumTile(
        int32_t st, int32_t len, bool uniDst, int32_t d0)
    {
        if (uniDst) {
            MeTreeReduceRows(pScr0_, pTile_, len, 32);
            MeDma::MaskLow(32);
            vadd(pAcc_ + d0 * 32, pAcc_ + d0 * 32, pScr0_, 1, 1, 1, 1, 4, 4, 4);
            pipe_barrier(PIPE_V);
            return;
        }
        MeAccumDstRows(pAcc_, pTile_, pDst_ + st, len, 32, 32, 32);
    }

    __aicore__ __attribute__((always_inline)) int32_t ProcessSingleTile(
        const MeExecArgs& args, int32_t eLo, int32_t st, int32_t len,
        int32_t vid, bool fastHandoff, bool uniDst, int32_t d0)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        float zeroVal = 0.0f;
        MeDma::Fetch(pTile_, geo + static_cast<int64_t>(eLo + st) * 32, static_cast<uint16_t>(len * 4));
        MeDma::MaskAll();
        uint8_t rep8 = static_cast<uint8_t>((len + 7) >> 3);
        for (int32_t b = 0; b < 4; ++b) {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(pScr0_ + b * 8),
                     reinterpret_cast<__ubuf__ uint32_t*>(pSrc_ + st),
                     static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pPs_ + b * 8)), 32, 4, rep8);
        }
        MePipeSync::Mte2ToV();
        pipe_barrier(PIPE_V);
        vadd(pTile_, pTile_, pScr0_, static_cast<uint8_t>(len >> 1), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (!uniDst) {
            MeDma::MaskLow(32);
            for (int32_t i = 0; i < len; ++i) {
                vadd(pTile_ + i * 32, pTile_ + i * 32, pPd_ + pDst_[st + i] * 32, 1, 1, 1, 1, 4, 4, 4);
            }
            pipe_barrier(PIPE_V);
        }
        MeFastActRaw(pTile_, pScr0_, pScr1_, len * 32, args.actMode);
        if (fastHandoff) {
            MeDma::MaskAll();
            vadds(pProd_ + st * 32, pTile_, zeroVal, static_cast<uint8_t>(len >> 1), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        bool holdFirst = fastHandoff && (vid == 0) && (st == 0);
        if (!holdFirst) {
            MePipeSync::VToMte3();
            MeDma::Commit(geo + static_cast<int64_t>(eLo + st) * 32, pTile_, static_cast<uint16_t>(len * 4));
        }
        if (fastHandoff) {
            AccumTile(st, len, uniDst, d0);
        }
        MePipeSync::VToMte2();
        if (!holdFirst) {
            MePipeSync::Mte3ToM2();
        }
        return holdFirst ? len : 0;
    }

    __aicore__ __attribute__((always_inline)) int32_t StreamTiles(
        const MeExecArgs& args, int32_t eLo, int32_t eCnt, int32_t maxLen,
        int32_t vid, bool fastHandoff, bool uniDst, int32_t d0)
    {
        int32_t holdLen = 0;
        for (int32_t st = 0; st < maxLen; st += kMeCubeTile32) {
            AscendC::CrossCoreWaitFlag(5);
            if (st >= eCnt) {
                continue;
            }
            int32_t len = (st + kMeCubeTile32 <= eCnt) ? kMeCubeTile32 : (eCnt - st);
            int32_t curHold = ProcessSingleTile(args, eLo, st, len, vid, fastHandoff, uniDst, d0);
            if (curHold > 0) {
                holdLen = curHold;
            }
        }
        return holdLen;
    }

    __aicore__ __attribute__((always_inline)) void RefineUniDstAccum(
        __gm__ float* geo, int32_t numNodes, int32_t eCnt, int32_t vid, int32_t d0)
    {
        float halfVal = 0.5f;
        float zeroVal = 0.0f;
        MeDma::MaskLow(32);
        vmuls(pTot_, pAcc_ + d0 * 32, halfVal, 1, 1, 1, 4, 4);
        pipe_barrier(PIPE_V);
        if (vid > 0) {
            MeDma::Fetch(pTile_, geo, static_cast<uint16_t>(vid * numNodes * 4));
            MePipeSync::Mte2ToV();
            MeDma::MaskLow(32);
            for (int32_t g = 0; g < vid; ++g) {
                vadd(pTot_, pTot_, pTile_ + (g * numNodes + d0) * 32, 1, 1, 1, 1, 4, 4, 4);
                pipe_barrier(PIPE_V);
            }
        }
        MeDma::MaskLow(32);
        vadds(pScr1_, pTot_, zeroVal, 1, 1, 1, 4, 4);
        vadds(pScr1_ + 32, pTot_, zeroVal, 1, 1, 1, 4, 4);
        vector_dup(pOut_, zeroVal, 1, 1, 1, 4, 4);
        pipe_barrier(PIPE_V);
        for (int32_t off = 0; off < eCnt; off += 128) {
            int32_t cur = (off + 128 <= eCnt) ? 128 : (eCnt - off);
            MeDma::MaskAll();
            uint8_t r64 = static_cast<uint8_t>(cur >> 1);
            vadd(pTile_, pProd_ + off * 32, pScr1_, r64, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vsub(pTile_, pTile_, pScr1_, r64, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            MeTreeReduceRows(pScr0_, pTile_, cur, 32);
            MeDma::MaskLow(32);
            vadd(pOut_, pOut_, pScr0_, 1, 1, 1, 1, 4, 4, 4);
            pipe_barrier(PIPE_V);
        }
        MeDma::MaskLow(32);
        vadds(pAcc_ + d0 * 32, pOut_, zeroVal, 1, 1, 1, 4, 4);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodeMat(const MeExecArgs& args)
    {
        uint8_t nrep = static_cast<uint8_t>((args.numNodes + 1) >> 1);
        MeFastMat::TransposeSquare(pWT_, pProd_, pTrOff_, 32);
        MeFastMat::TransposeSquare(pWT_ + 1024, pProd_ + 1024, pTrOff_, 32);
        pipe_barrier(PIPE_V);
        MeFastMat::MatMul32(pOut_, pNode_, pWT_, pTot_, pWT_ + 1024, pScr0_, pScr1_, pProd_, args.numNodes, true);
        MeDma::MaskLow(32);
        vadd(pOut_, pOut_, pBn_, static_cast<uint8_t>(args.numNodes), 1, 1, 1, 4, 4, 0);
        pipe_barrier(PIPE_V);
        MeFastActRaw(pOut_, pScr0_, pScr1_, args.numNodes * 32, args.actMode);
        if (args.useRes != 0) {
            MeDma::MaskAll();
            vadd(pOut_, pOut_, pNode_, nrep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        MePipeSync::VToMte3();
        MeDma::Commit((__gm__ float*)args.gmNout, pOut_, static_cast<uint16_t>(args.numNodes * 4));
        pipe_barrier(PIPE_MTE3);
    }

    __aicore__ __attribute__((always_inline)) void GatherAndSumPartials(
        const MeExecArgs& args, int32_t gAiv, int32_t holdLen)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        if (gAiv > 1) {
            MeDma::Fetch(pTile_, geo + static_cast<int64_t>(args.numNodes) * 32,
                         static_cast<uint16_t>((gAiv - 1) * args.numNodes * 4));
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            MeDma::Commit(geo, pProd_, static_cast<uint16_t>(holdLen * 4));
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        } else {
            MePipeSync::VToMte3();
            MeDma::Commit(geo, pProd_, static_cast<uint16_t>(holdLen * 4));
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        }
        float zeroVal = 0.0f;
        uint8_t nrep = static_cast<uint8_t>((args.numNodes + 1) >> 1);
        MeDma::MaskAll();
        vadds(pTot_, pAcc_, zeroVal, nrep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t g = 0; g < gAiv - 1; ++g) {
            vadd(pTot_, pTot_, pTile_ + g * args.numNodes * 32, nrep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWn, 256);
        MePipeSync::Mte2ToV();
        FinalizeNodeMat(args);
    }

    __aicore__ __attribute__((always_inline)) void RunFastHandoff(
        const MeExecArgs& args, int32_t eCnt, int32_t vid, int32_t gAiv,
        bool uniDst, int32_t d0, int32_t holdLen)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        if (vid == 0) {
            MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, 4);
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(2);
        AscendC::CrossCoreWaitFlag(2);
        MePipeSync::VToMte3();
        MeDma::Commit(geo + static_cast<int64_t>(vid * args.numNodes) * 32,
                      pAcc_, static_cast<uint16_t>(args.numNodes * 4));
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(3);
        AscendC::CrossCoreWaitFlag(3);
        if (uniDst && eCnt > 0) {
            RefineUniDstAccum(geo, args.numNodes, eCnt, vid, d0);
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(4);
        AscendC::CrossCoreWaitFlag(4);
        if (uniDst && eCnt > 0) {
            MePipeSync::VToMte3();
            MeDma::Commit(geo + static_cast<int64_t>(vid * args.numNodes + d0) * 32, pAcc_ + d0 * 32, 4);
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
        AscendC::CrossCoreWaitFlag(6);
        if (vid == 0) {
            GatherAndSumPartials(args, gAiv, holdLen);
        }
    }

    __aicore__ __attribute__((always_inline)) void RunStandardReduce(const MeExecArgs& args, int32_t vid)
    {
        if (vid == 0) {
            MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWn, 256);
            MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, 4);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(3);
        AscendC::CrossCoreWaitFlag(3);
        if (vid != 0) {
            return;
        }
        auto* geo = (__gm__ float*)args.gmEout;
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        float zeroVal = 0.0f;
        uint8_t nrep = static_cast<uint8_t>((args.numNodes + 1) >> 1);
        MeDma::MaskAll();
        vector_dup(pTot_, zeroVal, nrep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t off = 0; off < args.numEdges; off += 128) {
            int32_t cur = (off + 128 <= args.numEdges) ? 128 : (args.numEdges - off);
            MeDma::Fetch(pTile_, geo + static_cast<int64_t>(off) * 32, static_cast<uint16_t>(cur * 4));
            MeDma::Fetch(pDst_, gei + args.numEdges + off, static_cast<uint16_t>((cur + 7) >> 3));
            MePipeSync::Mte2ToV();
            MePipeSync::Mte2ToS();
            MeDma::MaskLow(32);
            for (int32_t i = 0; i < cur; ++i) {
                int32_t ds = pDst_[i];
                vadd(pTot_ + ds * 32, pTot_ + ds * 32, pTile_ + i * 32, 1, 1, 1, 1, 4, 4, 4);
                pipe_barrier(PIPE_V);
            }
            MePipeSync::VToMte2();
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        FinalizeNodeMat(args);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbNode_, tbBe_, tbBn_, tbWT_, tbTrOff_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbPs_, tbPd_, tbAcc_, tbTot_, tbOut_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbSrc_, tbDst_, tbTile_, tbScr0_, tbScr1_, tbProd_;
    __ubuf__ float* pNode_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ float* pWT_;
    __ubuf__ uint32_t* pTrOff_;
    __ubuf__ float* pPs_;
    __ubuf__ float* pPd_;
    __ubuf__ float* pAcc_;
    __ubuf__ float* pTot_;
    __ubuf__ float* pOut_;
    __ubuf__ int32_t* pSrc_;
    __ubuf__ int32_t* pDst_;
    __ubuf__ float* pTile_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
    __ubuf__ float* pProd_;
};

#endif

}

#endif
