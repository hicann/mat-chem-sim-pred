/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_FRONT64_H
#define KUNIT_ME_AIV_FRONT64_H

#include "kunit_me_vec_prim.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeCube64FrontAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args)
    {
        InitBuffers();
        int32_t sub = static_cast<int32_t>(get_subblockid());
        int32_t gAiv = args.numAic * 2;
        int32_t vid = args.blkId * 2 + sub;
        int32_t nLo = 0;
        int32_t nHi = 0;
        MeSplitBlkShift(args.numNodes, 4, vid, gAiv, nLo, nHi);
        int32_t eLow = 2 * args.numNodes;
        MeRange3 uBlk = MeSplitBlk16Pair(eLow, args.numEdges - eLow, args.blkId, gAiv);
        MeRange3 lBlk = MeSplitBlk16Pair(0, eLow, args.blkId, gAiv);
        int32_t uLo = (sub == 0) ? uBlk.lo : uBlk.mid;
        int32_t uCnt = ((sub == 0) ? uBlk.mid : uBlk.hi) - uLo;
        int32_t lLo = (sub == 0) ? lBlk.lo : lBlk.mid;
        int32_t lCnt = ((sub == 0) ? lBlk.mid : lBlk.hi) - lLo;

        ZeroNodesAndPreload(args, nLo, nHi - nLo, uLo, uCnt);
        RunUpperEdges(args, uLo, uCnt, uBlk.maxSub);
        PreloadLowerEdges(args, lLo, lCnt);
        RunLowerEdges(args, lLo, lCnt, lBlk.maxSub);
        FinalizeNodes(args, nLo, nHi - nLo);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbSrc_, 4096);
        pipe_.InitBuffer(tbDst_, 4096);
        pipe_.InitBuffer(tbTile_, 16384);
        pipe_.InitBuffer(tbTmpA_, 16384);
        pipe_.InitBuffer(tbTmpB_, 16384);
        pipe_.InitBuffer(tbLow_, 114688);
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pSrc_ = (__ubuf__ int32_t*)tbSrc_.Get<int32_t>().GetPhyAddr();
        pDst_ = (__ubuf__ int32_t*)tbDst_.Get<int32_t>().GetPhyAddr();
        pTile_ = (__ubuf__ float*)tbTile_.Get<float>().GetPhyAddr();
        pTmpA_ = (__ubuf__ float*)tbTmpA_.Get<float>().GetPhyAddr();
        pTmpB_ = (__ubuf__ float*)tbTmpB_.Get<float>().GetPhyAddr();
        pLow_ = (__ubuf__ float*)tbLow_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) void ZeroNodesAndPreload(
        const MeExecArgs& args, int32_t nLo, int32_t nCnt, int32_t uLo, int32_t uCnt)
    {
        auto* gno = (__gm__ float*)args.gmNout;
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        if (nCnt > 0) {
            int32_t zc = (nCnt <= 64) ? nCnt : 64;
            float zeroVal = 0.0f;
            MeDma::MaskAll();
            vector_dup(pTile_, zeroVal, static_cast<uint8_t>(zc), 1, 1, 8, 8);
            MePipeSync::VToMte3();
            for (int32_t off = 0; off < nCnt; off += 64) {
                int32_t cur = (off + 64 <= nCnt) ? 64 : (nCnt - off);
                MeDma::Commit(gno + static_cast<int64_t>(nLo + off) * 64, pTile_, static_cast<uint16_t>(cur * 8));
            }
            MePipeSync::Mte3ToM2();
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(9);
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, 8);
        MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, 8);
        if (uCnt > 0) {
            MeDma::Fetch(pSrc_, gei + uLo, static_cast<uint16_t>(uCnt >> 3));
            MeDma::Fetch(pDst_, gei + args.numEdges + uLo, static_cast<uint16_t>(uCnt >> 3));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        AscendC::CrossCoreWaitFlag(0);
        AscendC::CrossCoreWaitFlag(9);
    }

    __aicore__ __attribute__((always_inline)) void CommitEdgeTile(
        __gm__ float* geo, __gm__ float* gno, __ubuf__ float* pAdd,
        int32_t eLo, int32_t off, int32_t cur, int32_t actMode)
    {
        int64_t eBase = static_cast<int64_t>(eLo + off) * 64;
        MeDma::Fetch(pTile_, geo + eBase, static_cast<uint16_t>(cur * 8));
        MePipeSync::Mte2ToV();
        MeDma::MaskAll();
        vadd(pTile_, pTile_, pAdd, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        MeFastActRaw(pTile_, pTmpA_, pTmpB_, cur * 64, actMode);
        MePipeSync::VToMte3();
        MeDma::Commit(geo + eBase, pTile_, static_cast<uint16_t>(cur * 8));
        pipe_barrier(PIPE_MTE3);
        set_atomic_f32();
        for (int32_t i = 0; i < cur; ++i) {
            MeDma::Commit(gno + static_cast<int64_t>(pDst_[off + i]) * 64, pTile_ + i * 64, 8);
        }
        pipe_barrier(PIPE_MTE3);
        set_atomic_none();
        MePipeSync::Mte3ToM2();
    }

    __aicore__ __attribute__((always_inline)) void RunUpperEdges(
        const MeExecArgs& args, int32_t uLo, int32_t uCnt, int32_t uMaxSub)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        auto* gno = (__gm__ float*)args.gmNout;
        for (int32_t off = 0; off < uMaxSub; off += kMeCubeTile64) {
            int32_t cur = (off < uCnt) ? ((off + kMeCubeTile64 <= uCnt) ? kMeCubeTile64 : (uCnt - off)) : 0;
            if (cur > 0) {
                for (int32_t i = 0; i < cur; ++i) {
                    MeDma::Fetch(pTmpA_ + i * 64, geo + static_cast<int64_t>(pSrc_[off + i]) * 64, 8);
                    MeDma::Fetch(pTmpB_ + i * 64, geo + static_cast<int64_t>(args.numNodes + pDst_[off + i]) * 64, 8);
                }
                MePipeSync::Mte2ToV();
                MeDma::MaskAll();
                vadd(pTmpA_, pTmpA_, pTmpB_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(pTmpA_, pTmpA_, pBe_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
            }
            AscendC::CrossCoreWaitFlag(1);
            if (cur > 0) {
                CommitEdgeTile(geo, gno, pTmpA_, uLo, off, cur, args.actMode);
            }
        }
    }

    __aicore__ __attribute__((always_inline)) void PreloadLowerEdges(
        const MeExecArgs& args, int32_t lLo, int32_t lCnt)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        if (lCnt > 0) {
            MeDma::Fetch(pSrc_, gei + lLo, static_cast<uint16_t>(lCnt >> 3));
            MeDma::Fetch(pDst_, gei + args.numEdges + lLo, static_cast<uint16_t>(lCnt >> 3));
            MePipeSync::Mte2ToS();
            for (int32_t off = 0; off < lCnt; off += 64) {
                int32_t cur = (off + 64 <= lCnt) ? 64 : (lCnt - off);
                for (int32_t i = 0; i < cur; ++i) {
                    MeDma::Fetch(pLow_ + (off + i) * 64, geo + static_cast<int64_t>(pSrc_[off + i]) * 64, 8);
                    MeDma::Fetch(pTmpB_ + i * 64, geo + static_cast<int64_t>(args.numNodes + pDst_[off + i]) * 64, 8);
                }
                MePipeSync::Mte2ToV();
                MeDma::MaskAll();
                vadd(pLow_ + off * 64, pLow_ + off * 64, pTmpB_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(pLow_ + off * 64, pLow_ + off * 64, pBe_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                MePipeSync::VToMte2();
            }
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(10);
        AscendC::CrossCoreWaitFlag(10);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(2);
    }

    __aicore__ __attribute__((always_inline)) void RunLowerEdges(
        const MeExecArgs& args, int32_t lLo, int32_t lCnt, int32_t lMaxSub)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        auto* gno = (__gm__ float*)args.gmNout;
        for (int32_t off = 0; off < lMaxSub; off += kMeCubeTile64) {
            int32_t cur = (off < lCnt) ? ((off + kMeCubeTile64 <= lCnt) ? kMeCubeTile64 : (lCnt - off)) : 0;
            AscendC::CrossCoreWaitFlag(3);
            if (cur > 0) {
                CommitEdgeTile(geo, gno, pLow_ + off * 64, lLo, off, cur, args.actMode);
            }
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(11);
        AscendC::CrossCoreWaitFlag(11);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodes(
        const MeExecArgs& args, int32_t nLo, int32_t nCnt)
    {
        auto* gno = (__gm__ float*)args.gmNout;
        auto* gn = (__gm__ const float*)args.gmNode;
        AscendC::CrossCoreWaitFlag(5);
        for (int32_t off = 0; off < nCnt; off += 64) {
            int32_t cur = (off + 64 <= nCnt) ? 64 : (nCnt - off);
            int64_t nBase = static_cast<int64_t>(nLo + off) * 64;
            MeDma::Fetch(pTile_, gno + nBase, static_cast<uint16_t>(cur * 8));
            if (args.useRes != 0) {
                MeDma::Fetch(pTmpB_, gn + nBase, static_cast<uint16_t>(cur * 8));
            }
            MePipeSync::Mte2ToV();
            MeDma::MaskAll();
            vadd(pTile_, pTile_, pBn_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            MeFastActRaw(pTile_, pTmpA_, pLow_, cur * 64, args.actMode);
            if (args.useRes != 0) {
                vadd(pTile_, pTile_, pTmpB_, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            MePipeSync::VToMte3();
            MeDma::Commit(gno + nBase, pTile_, static_cast<uint16_t>(cur * 8));
            MePipeSync::Mte3ToM2();
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbBe_, tbBn_, tbSrc_, tbDst_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbTile_, tbTmpA_, tbTmpB_, tbLow_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ int32_t* pSrc_;
    __ubuf__ int32_t* pDst_;
    __ubuf__ float* pTile_;
    __ubuf__ float* pTmpA_;
    __ubuf__ float* pTmpB_;
    __ubuf__ float* pLow_;
};

#endif

}

#endif
