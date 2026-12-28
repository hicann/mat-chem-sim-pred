/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_WIDE64_H
#define KUNIT_ME_AIV_WIDE64_H

#include "kunit_me_vec_mat.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeWide64UbAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args)
    {
        int32_t vid = static_cast<int32_t>(get_block_idx()) * 2 + static_cast<int32_t>(get_subblockid());
        int32_t groups = static_cast<int32_t>(get_block_num()) * 2;
        int32_t nLo = 0;
        int32_t myN = 0;
        if (!MeResolveNodeSpan(args.numNodes, vid, groups, nLo, myN)) {
            return;
        }
        InitBuffers();
        int16_t myE[512];
        uint8_t myR[512];
        int32_t me = PreloadAndFilter(args, nLo, myN, myE, myR);
        if (me > 0) {
            RunEdgeBatches(args, nLo, myN, myE, myR, me);
        }
        FinalizeNodes(args, nLo, myN, me > 0);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbNode_, 32768);
        pipe_.InitBuffer(tbWT_, 49152);
        pipe_.InitBuffer(tbProd_, 49152);
        pipe_.InitBuffer(tbTrOff_, 16384);
        pipe_.InitBuffer(tbSrc_, 2048);
        pipe_.InitBuffer(tbDst_, 2048);
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbAgg_, 4096);
        pipe_.InitBuffer(tbPd_, 4096);
        pipe_.InitBuffer(tbEa_, 4096);
        pipe_.InitBuffer(tbEo_, 4096);
        pipe_.InitBuffer(tbScr0_, 6144);
        pipe_.InitBuffer(tbScr1_, 4096);
        pNode_ = (__ubuf__ float*)tbNode_.Get<float>().GetPhyAddr();
        pWT_ = (__ubuf__ float*)tbWT_.Get<float>().GetPhyAddr();
        pProd_ = (__ubuf__ float*)tbProd_.Get<float>().GetPhyAddr();
        pTrOff_ = (__ubuf__ uint32_t*)tbTrOff_.Get<uint32_t>().GetPhyAddr();
        pSrc_ = (__ubuf__ int32_t*)tbSrc_.Get<int32_t>().GetPhyAddr();
        pDst_ = (__ubuf__ int32_t*)tbDst_.Get<int32_t>().GetPhyAddr();
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pAgg_ = (__ubuf__ float*)tbAgg_.Get<float>().GetPhyAddr();
        pPd_ = (__ubuf__ float*)tbPd_.Get<float>().GetPhyAddr();
        pEa_ = (__ubuf__ float*)tbEa_.Get<float>().GetPhyAddr();
        pEo_ = (__ubuf__ float*)tbEo_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) int32_t PreloadAndFilter(
        const MeExecArgs& args, int32_t nLo, int32_t myN, int16_t* myE, uint8_t* myR)
    {
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        MeDma::Fetch(pSrc_, gei, static_cast<uint16_t>(args.numEdges >> 3));
        MeDma::Fetch(pDst_, gei + args.numEdges, static_cast<uint16_t>(args.numEdges >> 3));
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, 8);
        MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, 8);
        MeDma::Fetch(pNode_, (__gm__ const float*)args.gmNode, static_cast<uint16_t>(args.numNodes * 8));
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWe, 1536);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        float zeroVal = 0.0f;
        MeDma::MaskAll();
        vector_dup(pAgg_, zeroVal, static_cast<uint8_t>(myN), 1, 1, 8, 8);
        MeFastMat::BuildTrOffsets(pTrOff_, pWT_, 64);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        int32_t me = MeFilterIncomingEdges(pDst_, args.numEdges, nLo, myN, myE, myR, 512);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        return me;
    }

    __aicore__ __attribute__((always_inline)) void RunEdgeBatches(
        const MeExecArgs& args, int32_t nLo, int32_t myN,
        const int16_t* myE, const uint8_t* myR, int32_t me)
    {
        auto* gea = (__gm__ const float*)args.gmEa;
        auto* geo = (__gm__ float*)args.gmEout;
        MeFastMat::TransposeSquare(pWT_, pProd_, pTrOff_, 64);
        MeFastMat::TransposeSquare(pWT_ + 4096, pProd_ + 4096, pTrOff_, 64);
        MeFastMat::TransposeSquare(pWT_ + 8192, pProd_ + 8192, pTrOff_, 64);
        pipe_barrier(PIPE_V);
        MeFastMat::MatMul64(pPd_, pNode_ + nLo * 64, pWT_ + 4096, nullptr, nullptr, pProd_, pScr0_, myN, false);
        MeDma::MaskAll();
        vadd(pPd_, pPd_, pBe_, static_cast<uint8_t>(myN), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        float zeroVal = 0.0f;
        for (int32_t off = 0; off < me; off += 12) {
            int32_t cur = (off + 12 <= me) ? 12 : (me - off);
            if (off > 0) {
                MePipeSync::Mte3ToM2();
            }
            for (int32_t b = 0; b < cur; ++b) {
                MeDma::Fetch(pEa_ + b * 64, gea + static_cast<int64_t>(myE[off + b]) * 64, 8);
            }
            MeDma::MaskAll();
            for (int32_t b = 0; b < cur; ++b) {
                int32_t sc = pSrc_[myE[off + b]];
                vadds(pEo_ + b * 64, pNode_ + sc * 64, zeroVal, 1, 1, 1, 8, 8);
            }
            MePipeSync::Mte2ToV();
            pipe_barrier(PIPE_V);
            MeFastMat::MatMul64(pEa_, pEo_, pWT_, pEa_, pWT_ + 8192, pProd_, pScr0_, cur, true);
            MeDma::MaskAll();
            for (int32_t b = 0; b < cur; ++b) {
                vadd(pEa_ + b * 64, pEa_ + b * 64, pPd_ + static_cast<int32_t>(myR[off + b]) * 64,
                     1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            MeFastActRaw(pEa_, pScr0_, pScr1_, cur * 64, args.actMode);
            MePipeSync::VToMte3();
            for (int32_t b = 0; b < cur; ++b) {
                MeDma::Commit(geo + static_cast<int64_t>(myE[off + b]) * 64, pEa_ + b * 64, 8);
            }
            MeAccumDstRows(pAgg_, pEa_, myR + off, cur, 64, 64, 64);
        }
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodes(
        const MeExecArgs& args, int32_t nLo, int32_t myN, bool hasEdges)
    {
        MePipeSync::VToMte2();
        MeDma::Fetch(pProd_, (__gm__ const float*)args.gmWn, 1024);
        MePipeSync::Mte2ToV();
        MeFastMat::TransposeSquare(pWT_, pProd_, pTrOff_, 64);
        MeFastMat::TransposeSquare(pWT_ + 4096, pProd_ + 4096, pTrOff_, 64);
        pipe_barrier(PIPE_V);
        MeFastMat::MatMul64(pEo_, pNode_ + nLo * 64, pWT_, pAgg_, pWT_ + 4096, pProd_, pScr0_, myN, hasEdges);
        MeDma::MaskAll();
        vadd(pEo_, pEo_, pBn_, static_cast<uint8_t>(myN), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        MeFastActRaw(pEo_, pScr0_, pScr1_, myN * 64, args.actMode);
        if (args.useRes != 0) {
            MeDma::MaskAll();
            vadd(pEo_, pEo_, pNode_ + nLo * 64, static_cast<uint8_t>(myN), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        MePipeSync::VToMte3();
        MeDma::Commit((__gm__ float*)args.gmNout + static_cast<int64_t>(nLo) * 64,
                      pEo_, static_cast<uint16_t>(myN * 8));
        pipe_barrier(PIPE_MTE3);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbNode_, tbWT_, tbProd_, tbTrOff_, tbSrc_, tbDst_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbBe_, tbBn_, tbAgg_, tbPd_, tbEa_, tbEo_, tbScr0_, tbScr1_;
    __ubuf__ float* pNode_;
    __ubuf__ float* pWT_;
    __ubuf__ float* pProd_;
    __ubuf__ uint32_t* pTrOff_;
    __ubuf__ int32_t* pSrc_;
    __ubuf__ int32_t* pDst_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ float* pAgg_;
    __ubuf__ float* pPd_;
    __ubuf__ float* pEa_;
    __ubuf__ float* pEo_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
};

#endif

}

#endif
