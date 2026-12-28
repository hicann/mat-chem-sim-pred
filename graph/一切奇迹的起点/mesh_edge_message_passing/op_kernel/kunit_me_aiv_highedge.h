/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_HIGHEDGE_H
#define KUNIT_ME_AIV_HIGHEDGE_H

#include "kunit_me_vec_mat.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeHighEdgeAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args)
    {
        InitBuffers();
        int32_t vid = static_cast<int32_t>(get_block_idx()) * 2 + static_cast<int32_t>(get_subblockid());
        int32_t groups = static_cast<int32_t>(get_block_num()) * 2;
        int32_t eLo = 0;
        int32_t eHi = 0;
        int32_t nLo = 0;
        int32_t nHi = 0;
        MeSplitBlkShift(args.numEdges, 3, vid, groups, eLo, eHi);
        MeSplitRange(args.numNodes, vid, groups, nLo, nHi);
        int32_t eCnt = eHi - eLo;
        int32_t myN = nHi - nLo;
        bool uniDst = false;
        int32_t d0 = 0;
        LoadAndTranspose(args, vid, eLo, eCnt, uniDst, d0);
        ComputeAndCommitEdges(args, eLo, eCnt, uniDst, d0);
        FinalizeNodes(args, nLo, myN);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbNode_, 8192);
        pipe_.InitBuffer(tbWT_, 20480);
        pipe_.InitBuffer(tbProd_, 61440);
        pipe_.InitBuffer(tbTrOff_, 4096);
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbPs_, 8192);
        pipe_.InitBuffer(tbPd_, 8192);
        pipe_.InitBuffer(tbAgg_, 8192);
        pipe_.InitBuffer(tbSrc_, 1024);
        pipe_.InitBuffer(tbDst_, 1024);
        pipe_.InitBuffer(tbEa_, 16384);
        pipe_.InitBuffer(tbEo_, 16384);
        pipe_.InitBuffer(tbScr0_, 16384);
        pipe_.InitBuffer(tbScr1_, 16384);
        pNode_ = (__ubuf__ float*)tbNode_.Get<float>().GetPhyAddr();
        pWT_ = (__ubuf__ float*)tbWT_.Get<float>().GetPhyAddr();
        pProd_ = (__ubuf__ float*)tbProd_.Get<float>().GetPhyAddr();
        pTrOff_ = (__ubuf__ uint32_t*)tbTrOff_.Get<uint32_t>().GetPhyAddr();
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pPs_ = (__ubuf__ float*)tbPs_.Get<float>().GetPhyAddr();
        pPd_ = (__ubuf__ float*)tbPd_.Get<float>().GetPhyAddr();
        pAgg_ = (__ubuf__ float*)tbAgg_.Get<float>().GetPhyAddr();
        pSrc_ = (__ubuf__ int32_t*)tbSrc_.Get<int32_t>().GetPhyAddr();
        pDst_ = (__ubuf__ int32_t*)tbDst_.Get<int32_t>().GetPhyAddr();
        pEa_ = (__ubuf__ float*)tbEa_.Get<float>().GetPhyAddr();
        pEo_ = (__ubuf__ float*)tbEo_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) void LoadAndTranspose(
        const MeExecArgs& args, int32_t vid, int32_t eLo, int32_t eCnt, bool& uniDst, int32_t& d0)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const int32_t dBlk = dim >> 3;
        float zeroVal = 0.0f;
        MeDma::MaskAll();
        vector_dup(pAgg_, zeroVal, static_cast<uint8_t>((args.numNodes * dim + 63) >> 6), 1, 1, 8, 8);
        if (vid == 0) {
            MePipeSync::VToMte3();
            MeDma::Commit((__gm__ float*)args.gmNout, pAgg_, static_cast<uint16_t>((args.numNodes * dim) >> 3));
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
        MeDma::Fetch(pNode_, (__gm__ const float*)args.gmNode, static_cast<uint16_t>((args.numNodes * dim) >> 3));
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWe, static_cast<uint16_t>((3 * dd) >> 3));
        MeDma::Fetch(pProd_ + 3 * dd, (__gm__ const float*)args.gmWn, static_cast<uint16_t>((2 * dd) >> 3));
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, static_cast<uint16_t>(dBlk));
        MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, static_cast<uint16_t>(dBlk));
        if (eCnt > 0) {
            auto* gei = (__gm__ const int32_t*)args.gmEi;
            MeDma::Fetch(pSrc_, gei + eLo, static_cast<uint16_t>(eCnt >> 3));
            MeDma::Fetch(pDst_, gei + args.numEdges + eLo, static_cast<uint16_t>(eCnt >> 3));
            MeDma::Fetch(pEa_, (__gm__ const float*)args.gmEa + static_cast<int64_t>(eLo) * dim,
                         static_cast<uint16_t>((eCnt * dim) >> 3));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        MeFastMat::BuildTrOffsets(pTrOff_, pScr0_, dim);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        for (int32_t m = 0; m < 5; ++m) {
            MeFastMat::TransposeSquare(pWT_ + m * dd, pProd_ + m * dd, pTrOff_, dim);
        }
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        uniDst = MeDetectUniDst(pDst_, eCnt, d0);
    }

    __aicore__ __attribute__((always_inline)) void PreprojectNodes(
        const MeExecArgs& args, bool uniDst, int32_t d0)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        MeFastMat::MatMulSq(dim, pPs_, pNode_, pWT_, nullptr, nullptr, pScr0_, pScr1_, pProd_, args.numNodes, false);
        if (uniDst) {
            MeFastMat::MatMulSq(dim, pPd_, pNode_ + d0 * dim, pWT_ + dd, nullptr, nullptr,
                                pScr0_, pScr1_, pProd_, 1, false);
            MeDma::MaskLow(dim);
            vadd(pPd_, pPd_, pBe_, 1, 1, 1, 1, dBlk, dBlk, 0);
            pipe_barrier(PIPE_V);
            vadd(pPs_, pPs_, pPd_, static_cast<uint8_t>(args.numNodes), 1, 1, 1, dBlk, dBlk, 0);
            pipe_barrier(PIPE_V);
            return;
        }
        MeFastMat::MatMulSq(dim, pPd_, pNode_, pWT_ + dd, nullptr, nullptr,
                            pScr0_, pScr1_, pProd_, args.numNodes, false);
        MeDma::MaskLow(dim);
        vadd(pPd_, pPd_, pBe_, static_cast<uint8_t>(args.numNodes), 1, 1, 1, dBlk, dBlk, 0);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) void CommitAggAndEdges(
        const MeExecArgs& args, int32_t eLo, int32_t eCnt, bool uniDst, int32_t d0)
    {
        const int32_t dim = args.dimN;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        auto* gno = (__gm__ float*)args.gmNout;
        AscendC::CrossCoreWaitFlag(0);
        set_atomic_f32();
        if (uniDst) {
            MeDma::Commit(gno + static_cast<int64_t>(d0) * dim, pAgg_ + d0 * dim, dBlk);
        } else if (eCnt > 0) {
            MeDma::Commit(gno, pAgg_, static_cast<uint16_t>((args.numNodes * dim) >> 3));
        }
        pipe_barrier(PIPE_MTE3);
        set_atomic_none();
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(1);
        if (eCnt > 0) {
            MeDma::Commit((__gm__ float*)args.gmEout + static_cast<int64_t>(eLo) * dim,
                          pEo_, static_cast<uint16_t>((eCnt * dim) >> 3));
        }
    }

    __aicore__ __attribute__((always_inline)) void ComputeAndCommitEdges(
        const MeExecArgs& args, int32_t eLo, int32_t eCnt, bool uniDst, int32_t d0)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        PreprojectNodes(args, uniDst, d0);
        if (eCnt > 0) {
            MeFastMat::MatMulSq(dim, pEo_, pEa_, pWT_ + 2 * dd, nullptr, nullptr, pScr0_, pScr1_, pProd_, eCnt, false);
            MeDma::MaskLow(dim);
            for (int32_t i = 0; i < eCnt; ++i) {
                vadd(pEo_ + i * dim, pEo_ + i * dim, pPs_ + pSrc_[i] * dim, 1, 1, 1, 1, dBlk, dBlk, dBlk);
            }
            pipe_barrier(PIPE_V);
            if (!uniDst) {
                for (int32_t i = 0; i < eCnt; ++i) {
                    vadd(pEo_ + i * dim, pEo_ + i * dim, pPd_ + pDst_[i] * dim, 1, 1, 1, 1, dBlk, dBlk, dBlk);
                }
                pipe_barrier(PIPE_V);
            }
            MeFastActRaw(pEo_, pScr0_, pScr1_, eCnt * dim, args.actMode);
            if (uniDst) {
                MeTreeReduceRows(pScr0_, pEo_, eCnt, dim);
                MeDma::MaskLow(dim);
                vadd(pAgg_ + d0 * dim, pAgg_ + d0 * dim, pScr0_, 1, 1, 1, 1, dBlk, dBlk, dBlk);
                pipe_barrier(PIPE_V);
            } else {
                MeAccumDstRows(pAgg_, pEo_, pDst_, eCnt, dim, dim, dim);
            }
            MePipeSync::VToMte3();
        }
        CommitAggAndEdges(args, eLo, eCnt, uniDst, d0);
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodes(
        const MeExecArgs& args, int32_t nLo, int32_t myN)
    {
        const int32_t dim = args.dimN;
        const int32_t dd = dim * dim;
        const uint8_t dBlk = static_cast<uint8_t>(dim >> 3);
        if (myN > 0) {
            MeFastMat::MatMulSq(dim, pPs_, pNode_ + nLo * dim, pWT_ + 3 * dd, nullptr, nullptr,
                                pScr0_, pScr1_, pProd_, myN, false);
            MeDma::MaskLow(dim);
            vadd(pPs_, pPs_, pBn_, static_cast<uint8_t>(myN), 1, 1, 1, dBlk, dBlk, 0);
            pipe_barrier(PIPE_V);
        }
        AscendC::CrossCoreWaitFlag(1);
        if (myN <= 0) {
            return;
        }
        auto* gno = (__gm__ float*)args.gmNout;
        MeDma::Fetch(pPd_, gno + static_cast<int64_t>(nLo) * dim, static_cast<uint16_t>((myN * dim) >> 3));
        MePipeSync::Mte2ToV();
        MePipeSync::Mte3ToV();
        MeFastMat::MatMulSq(dim, pEo_, pPd_, pWT_ + 4 * dd, nullptr, nullptr, pScr0_, pScr1_, pProd_, myN, false);
        int32_t nf = myN * dim;
        MeAddHalfStep(pPs_, pPs_, pEo_, nf);
        MeFastActRaw(pPs_, pScr0_, pScr1_, nf, args.actMode);
        if (args.useRes != 0) {
            MeAddHalfStep(pPs_, pPs_, pNode_ + nLo * dim, nf);
        }
        MePipeSync::VToMte3();
        MeDma::Commit(gno + static_cast<int64_t>(nLo) * dim, pPs_, static_cast<uint16_t>((myN * dim) >> 3));
        pipe_barrier(PIPE_MTE3);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbNode_, tbWT_, tbProd_, tbTrOff_, tbBe_, tbBn_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbPs_, tbPd_, tbAgg_, tbSrc_, tbDst_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbEa_, tbEo_, tbScr0_, tbScr1_;
    __ubuf__ float* pNode_;
    __ubuf__ float* pWT_;
    __ubuf__ float* pProd_;
    __ubuf__ uint32_t* pTrOff_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ float* pPs_;
    __ubuf__ float* pPd_;
    __ubuf__ float* pAgg_;
    __ubuf__ int32_t* pSrc_;
    __ubuf__ int32_t* pDst_;
    __ubuf__ float* pEa_;
    __ubuf__ float* pEo_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
};

#endif

}

#endif
