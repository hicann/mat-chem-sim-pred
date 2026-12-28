/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_FASTSMALL_H
#define KUNIT_ME_AIV_FASTSMALL_H

#include "kunit_me_vec_mat.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeFastSmallPullAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args, int32_t vid, int32_t groups)
    {
        int32_t nLo = 0;
        int32_t myN = 0;
        if (!MeResolveNodeSpan(args.numNodes, vid, groups, nLo, myN)) {
            return;
        }
        InitBuffers();
        int16_t myE[512];
        uint8_t myR[512];
        uint8_t mySc[512];
        int32_t preE = 0;
        int32_t me = PreloadAndFilter(args, nLo, myN, myE, myR, mySc, preE);
        if (me > 0) {
            RunEdgeBatches(args, nLo, myN, myE, myR, mySc, me, preE);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        FinalizeNodes(args, nLo, myN, me > 0);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbNode_, 8192);
        pipe_.InitBuffer(tbWT_, 20480);
        pipe_.InitBuffer(tbProd_, 61440);
        pipe_.InitBuffer(tbWnRaw_, 8192);
        pipe_.InitBuffer(tbTrOff_, 4096);
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbEi_, 4096);
        pipe_.InitBuffer(tbEa_, 16384);
        pipe_.InitBuffer(tbPd_, 2048);
        pipe_.InitBuffer(tbAgg_, 2048);
        pipe_.InitBuffer(tbNo_, 2048);
        pipe_.InitBuffer(tbEo_, 4096);
        pipe_.InitBuffer(tbDup0_, 8192);
        pipe_.InitBuffer(tbDup1_, 8192);
        pipe_.InitBuffer(tbScr0_, 4096);
        pipe_.InitBuffer(tbScr1_, 4096);
        pNode_ = (__ubuf__ float*)tbNode_.Get<float>().GetPhyAddr();
        pWT_ = (__ubuf__ float*)tbWT_.Get<float>().GetPhyAddr();
        pProd_ = (__ubuf__ float*)tbProd_.Get<float>().GetPhyAddr();
        pWnRaw_ = (__ubuf__ float*)tbWnRaw_.Get<float>().GetPhyAddr();
        pTrOff_ = (__ubuf__ uint32_t*)tbTrOff_.Get<uint32_t>().GetPhyAddr();
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pEi_ = (__ubuf__ int32_t*)tbEi_.Get<int32_t>().GetPhyAddr();
        pEa_ = (__ubuf__ float*)tbEa_.Get<float>().GetPhyAddr();
        pPd_ = (__ubuf__ float*)tbPd_.Get<float>().GetPhyAddr();
        pAgg_ = (__ubuf__ float*)tbAgg_.Get<float>().GetPhyAddr();
        pNo_ = (__ubuf__ float*)tbNo_.Get<float>().GetPhyAddr();
        pEo_ = (__ubuf__ float*)tbEo_.Get<float>().GetPhyAddr();
        pDup0_ = (__ubuf__ float*)tbDup0_.Get<float>().GetPhyAddr();
        pDup1_ = (__ubuf__ float*)tbDup1_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) int32_t PreloadAndFilter(
        const MeExecArgs& args, int32_t nLo, int32_t myN,
        int16_t* myE, uint8_t* myR, uint8_t* mySc, int32_t& preE)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint16_t dBlk = static_cast<uint16_t>(dim >> 3);
        MeDma::Fetch(pEi_, (__gm__ const int32_t*)args.gmEi, static_cast<uint16_t>((2 * args.numEdges) >> 3));
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, dBlk);
        MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, dBlk);
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWe, static_cast<uint16_t>((3 * dd) >> 3));
        MeDma::Fetch(pNode_, (__gm__ const float*)args.gmNode, static_cast<uint16_t>((args.numNodes * dim) >> 3));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        float zeroVal = 0.0f;
        MeDma::MaskAll();
        vector_dup(pAgg_, zeroVal, static_cast<uint8_t>((myN * dim + 63) >> 6), 1, 1, 8, 8);
        MeFastMat::BuildTrOffsets(pTrOff_, pDup0_, dim);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        int32_t me = MeFilterIncomingEdges(pEi_ + args.numEdges, args.numEdges, nLo, myN, myE, myR, 512);
        for (int32_t i = 0; i < me; ++i) {
            mySc[i] = static_cast<uint8_t>(pEi_[myE[i]]);
        }
        int32_t maxPre = MeSafeDivI32(4096, dim);
        preE = (me <= maxPre) ? me : maxPre;
        auto* gea = (__gm__ const float*)args.gmEa;
        for (int32_t i = 0; i < preE; ++i) {
            MeDma::Fetch(pEa_ + i * dim, gea + static_cast<int64_t>(myE[i]) * dim, dBlk);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        MeDma::Fetch(pWnRaw_, (__gm__ const float*)args.gmWn, static_cast<uint16_t>((2 * dd) >> 3));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        MeFastMat::TransposeSquare(pWT_, pProd_, pTrOff_, dim);
        MeFastMat::TransposeSquare(pWT_ + dd, pProd_ + dd, pTrOff_, dim);
        MeFastMat::TransposeSquare(pWT_ + 2 * dd, pProd_ + 2 * dd, pTrOff_, dim);
        pipe_barrier(PIPE_V);
        return me;
    }

    __aicore__ __attribute__((always_inline)) void ProcessBatch(
        const MeExecArgs& args, const int16_t* myE, const uint8_t* myR, const uint8_t* mySc,
        int32_t off, int32_t cur, int32_t me, int32_t preE, int32_t bs)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        auto* gea = (__gm__ const float*)args.gmEa;
        auto* geo = (__gm__ float*)args.gmEout;
        __ubuf__ float* curEa = pEa_ + off * dim;
        if (off + cur > preE) {
            curEa = pEa_;
            for (int32_t i = 0; i < cur; ++i) {
                MeDma::Fetch(curEa + i * dim, gea + static_cast<int64_t>(myE[off + i]) * dim, dBlk);
            }
            MePipeSync::Mte2ToV();
        }
        float zeroVal = 0.0f;
        MeDma::MaskLow(dim);
        for (int32_t i = 0; i < cur; ++i) {
            vadds(pScr0_ + i * dim, pNode_ + static_cast<int32_t>(mySc[off + i]) * dim, zeroVal, 1, 1, 1, dBlk, dBlk);
        }
        pipe_barrier(PIPE_V);
        MeFastMat::MatMulSq(dim, pEo_, pScr0_, pWT_, curEa, pWT_ + 2 * dd, pDup0_, pDup1_, pProd_, cur, true);
        MeDma::MaskLow(dim);
        for (int32_t i = 0; i < cur; ++i) {
            vadd(pEo_ + i * dim, pEo_ + i * dim, pPd_ + static_cast<int32_t>(myR[off + i]) * dim,
                 1, 1, 1, 1, dBlk, dBlk, dBlk);
        }
        pipe_barrier(PIPE_V);
        MeFastActRaw(pEo_, pScr0_, pScr1_, cur * dim, args.actMode);
        MePipeSync::VToMte3();
        for (int32_t i = 0; i < cur; ++i) {
            MeDma::Commit(geo + static_cast<int64_t>(myE[off + i]) * dim, pEo_ + i * dim, dBlk);
        }
        MeAccumDstRows(pAgg_, pEo_, myR + off, cur, dim, dim, dim);
        if (off + bs < me) {
            MePipeSync::Mte3ToV();
            if (off + 2 * bs > preE) {
                MePipeSync::VToMte2();
            }
        }
    }

    __aicore__ __attribute__((always_inline)) void RunEdgeBatches(
        const MeExecArgs& args, int32_t nLo, int32_t myN,
        const int16_t* myE, const uint8_t* myR, const uint8_t* mySc, int32_t me, int32_t preE)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        MeFastMat::MatMulSq(dim, pPd_, pNode_ + nLo * dim, pWT_ + dd, nullptr, nullptr,
                            pDup0_, pDup1_, pProd_, myN, false);
        MeDma::MaskLow(dim);
        vadd(pPd_, pPd_, pBe_, static_cast<uint8_t>(myN), 1, 1, 1, dBlk, dBlk, 0);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const int32_t bs = (dim == 32) ? 30 : 32;
        for (int32_t off = 0; off < me; off += bs) {
            int32_t cur = (off + bs <= me) ? bs : (me - off);
            ProcessBatch(args, myE, myR, mySc, off, cur, me, preE, bs);
        }
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodes(
        const MeExecArgs& args, int32_t nLo, int32_t myN, bool hasEdges)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        MeFastMat::TransposeSquare(pWT_ + 3 * dd, pWnRaw_, pTrOff_, dim);
        MeFastMat::TransposeSquare(pWT_ + 4 * dd, pWnRaw_ + dd, pTrOff_, dim);
        pipe_barrier(PIPE_V);
        MeFastMat::MatMulSq(dim, pNo_, pNode_ + nLo * dim, pWT_ + 3 * dd, pAgg_, pWT_ + 4 * dd,
                            pDup0_, pDup1_, pProd_, myN, hasEdges);
        MeDma::MaskLow(dim);
        vadd(pNo_, pNo_, pBn_, static_cast<uint8_t>(myN), 1, 1, 1, dBlk, dBlk, 0);
        pipe_barrier(PIPE_V);
        MeFastActRaw(pNo_, pScr0_, pScr1_, myN * dim, args.actMode);
        if (args.useRes != 0) {
            MeAddHalfStep(pNo_, pNo_, pNode_ + nLo * dim, myN * dim);
        }
        MePipeSync::VToMte3();
        MeDma::Commit((__gm__ float*)args.gmNout + static_cast<int64_t>(nLo) * dim,
                      pNo_, static_cast<uint16_t>((myN * dim) >> 3));
        pipe_barrier(PIPE_MTE3);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbNode_, tbWT_, tbProd_, tbWnRaw_, tbTrOff_, tbBe_, tbBn_, tbEi_, tbEa_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbPd_, tbAgg_, tbNo_, tbEo_, tbDup0_, tbDup1_, tbScr0_, tbScr1_;
    __ubuf__ float* pNode_;
    __ubuf__ float* pWT_;
    __ubuf__ float* pProd_;
    __ubuf__ float* pWnRaw_;
    __ubuf__ uint32_t* pTrOff_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ int32_t* pEi_;
    __ubuf__ float* pEa_;
    __ubuf__ float* pPd_;
    __ubuf__ float* pAgg_;
    __ubuf__ float* pNo_;
    __ubuf__ float* pEo_;
    __ubuf__ float* pDup0_;
    __ubuf__ float* pDup1_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
};

#endif

}

#endif
