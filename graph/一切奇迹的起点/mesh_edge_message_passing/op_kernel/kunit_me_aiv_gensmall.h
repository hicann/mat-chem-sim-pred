/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_GENSMALL_H
#define KUNIT_ME_AIV_GENSMALL_H

#include "kunit_me_vec_mat.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeSmallPullAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args, int32_t vid, int32_t groups)
    {
        int32_t dpN = (args.dimN + 7) & ~7;
        int32_t dpE = (args.dimE + 7) & ~7;
        int32_t nLo = 0;
        int32_t myN = 0;
        if (!MeResolveNodeSpan(args.numNodes, vid, groups, nLo, myN)) {
            return;
        }
        InitBuffers();
        int16_t myE[512];
        uint8_t myR[512];
        uint8_t mySc[512];
        int32_t me = LoadGraphAndWeights(args, nLo, myN, dpN, dpE, myE, myR, mySc);
        if (me > 0) {
            RunEdgePhase(args, nLo, myN, dpE, myE, myR, mySc, me);
        }
        FinalizeNodePhase(args, nLo, myN, dpN, me > 0);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbStg_, 24832);
        pipe_.InitBuffer(tbNode64_, 16384);
        pipe_.InitBuffer(tbWeT_, 24576);
        pipe_.InitBuffer(tbWnT_, 20480);
        pipe_.InitBuffer(tbProd_, 40960);
        pipe_.InitBuffer(tbOff_, 10240);
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbEi_, 4096);
        pipe_.InitBuffer(tbPd_, 2048);
        pipe_.InitBuffer(tbAgg64_, 4096);
        pipe_.InitBuffer(tbNo_, 2816);
        pipe_.InitBuffer(tbEa64_, 4096);
        pipe_.InitBuffer(tbSrc64_, 4096);
        pipe_.InitBuffer(tbEo_, 2048);
        pipe_.InitBuffer(tbScr0_, 8192);
        pipe_.InitBuffer(tbScr1_, 4096);
        pNode64_ = (__ubuf__ float*)tbNode64_.Get<float>().GetPhyAddr();
        pWeT_ = (__ubuf__ float*)tbWeT_.Get<float>().GetPhyAddr();
        pWnT_ = (__ubuf__ float*)tbWnT_.Get<float>().GetPhyAddr();
        pProd_ = (__ubuf__ float*)tbProd_.Get<float>().GetPhyAddr();
        pStg_ = (__ubuf__ float*)tbStg_.Get<float>().GetPhyAddr();
        pOff_ = (__ubuf__ uint32_t*)tbOff_.Get<uint32_t>().GetPhyAddr();
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pEi_ = (__ubuf__ int32_t*)tbEi_.Get<int32_t>().GetPhyAddr();
        pPd_ = (__ubuf__ float*)tbPd_.Get<float>().GetPhyAddr();
        pAgg64_ = (__ubuf__ float*)tbAgg64_.Get<float>().GetPhyAddr();
        pNo_ = (__ubuf__ float*)tbNo_.Get<float>().GetPhyAddr();
        pEa64_ = (__ubuf__ float*)tbEa64_.Get<float>().GetPhyAddr();
        pSrc64_ = (__ubuf__ float*)tbSrc64_.Get<float>().GetPhyAddr();
        pEo_ = (__ubuf__ float*)tbEo_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) static void FetchAligned(
        __ubuf__ float* dst, const __gm__ float* src, int32_t cnt, int32_t pad)
    {
        if (cnt == pad) {
            MeDma::Fetch(dst, src, static_cast<uint16_t>(cnt >> 3));
        } else {
            copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ float*>(src),
                                      0, 1, static_cast<uint32_t>(cnt * 4), 0,
                                      static_cast<uint8_t>(pad - cnt), 0, 0);
        }
        MePipeSync::Mte2ToS();
    }

    __aicore__ __attribute__((always_inline)) static void LoadBiasPadded(
        __ubuf__ float* dst, const __gm__ float* src, int32_t dReal, int32_t dPad)
    {
        FetchAligned(dst, src, dReal, dPad);
        for (int32_t c = dReal; c < dPad; ++c) {
            dst[c] = 0.0f;
        }
        MePipeSync::SToV();
    }

    __aicore__ __attribute__((always_inline)) void PackRowsTo64(
        __ubuf__ float* dst64, int32_t nRows, int32_t dReal, uint32_t zOff)
    {
        float zF = static_cast<float>(static_cast<int32_t>(zOff));
        for (int32_t r0 = 0; r0 < nRows; r0 += 32) {
            int32_t cur = (r0 + 32 <= nRows) ? 32 : (nRows - r0);
            for (int32_t k = 0; k < 64; ++k) {
                pScr0_[k] = (k < dReal) ? static_cast<float>((r0 * dReal + k) * 4) : zF;
                pScr1_[k] = (k < dReal) ? static_cast<float>(dReal * 4) : 0.0f;
            }
            MePipeSync::SToV();
            MeDma::MaskAll();
            for (int32_t i = 0; i < cur; ++i) {
                vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(pOff_ + i * 64), pScr0_, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(pScr0_, pScr0_, pScr1_, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst64 + r0 * 64), pOff_,
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pStg_)), 8, static_cast<uint8_t>(cur));
            pipe_barrier(PIPE_V);
            MePipeSync::VToS();
        }
    }

    __aicore__ __attribute__((always_inline)) void TransposeRectTo64(
        __ubuf__ float* dstT, int32_t rowStart, int32_t kDim, int32_t dOut, int32_t dpOut, uint32_t zOff)
    {
        float zF = static_cast<float>(static_cast<int32_t>(zOff));
        for (int32_t k = 0; k < 64; ++k) {
            pScr0_[k] = (k < kDim) ? static_cast<float>(((rowStart + k) * dOut) * 4) : zF;
            pScr1_[k] = (k < kDim) ? 4.0f : 0.0f;
        }
        MePipeSync::SToV();
        MeDma::MaskAll();
        for (int32_t o = 0; o < dOut; ++o) {
            vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(pOff_ + o * 64), pScr0_, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(pScr0_, pScr0_, pScr1_, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        for (int32_t o = dOut; o < dpOut; ++o) {
            vector_dup(pOff_ + o * 64, zOff, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dstT), pOff_,
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pStg_)), 8, static_cast<uint8_t>(dpOut));
        pipe_barrier(PIPE_V);
        MePipeSync::VToS();
    }

    __aicore__ __attribute__((always_inline)) void MatMulRect64(
        __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, int32_t rows, int32_t dpOut, bool dual)
    {
        MeDma::MaskAll();
        for (int32_t r0 = 0; r0 < rows; r0 += 4) {
            int32_t cur = (r0 + 4 <= rows) ? 4 : (rows - r0);
            for (int32_t b = 0; b < cur; ++b) {
                vmul(pProd_ + b * dpOut * 64, w1T, x1 + (r0 + b) * 64,
                     static_cast<uint8_t>(dpOut), 1, 1, 1, 8, 8, 0);
            }
            if (dual) {
                pipe_barrier(PIPE_V);
                for (int32_t b = 0; b < cur; ++b) {
                    vmla(pProd_ + b * dpOut * 64, w2T, x2 + (r0 + b) * 64,
                         static_cast<uint8_t>(dpOut), 1, 1, 1, 8, 8, 0);
                }
            }
            pipe_barrier(PIPE_V);
            vcgadd(pScr0_, pProd_, static_cast<uint8_t>(cur * dpOut), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcgadd(out + r0 * dpOut, pScr0_, static_cast<uint8_t>(cur * (dpOut >> 3)), 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ __attribute__((always_inline)) void LoadWeightMatrices(
        const MeExecArgs& args, int32_t dpN, int32_t dpE, bool hasEdges)
    {
        if (hasEdges) {
            MePipeSync::VToMte2();
            int32_t weTot = (2 * args.dimN + args.dimE) * args.dimE;
            int32_t wePad = (weTot + 7) & ~7;
            FetchAligned(pStg_, (__gm__ const float*)args.gmWe, weTot, wePad);
            pStg_[wePad] = 0.0f;
            MePipeSync::SToV();
            uint32_t zWe = static_cast<uint32_t>(wePad * 4);
            TransposeRectTo64(pWeT_, 0, args.dimN, args.dimE, dpE, zWe);
            TransposeRectTo64(pWeT_ + dpE * 64, args.dimN, args.dimN, args.dimE, dpE, zWe);
            TransposeRectTo64(pWeT_ + 2 * dpE * 64, 2 * args.dimN, args.dimE, args.dimE, dpE, zWe);
        }
        MePipeSync::VToMte2();
        int32_t wnTot = (args.dimN + args.dimE) * args.dimN;
        int32_t wnPad = (wnTot + 7) & ~7;
        FetchAligned(pStg_, (__gm__ const float*)args.gmWn, wnTot, wnPad);
        pStg_[wnPad] = 0.0f;
        MePipeSync::SToV();
        uint32_t zWn = static_cast<uint32_t>(wnPad * 4);
        TransposeRectTo64(pWnT_, 0, args.dimN, args.dimN, dpN, zWn);
        TransposeRectTo64(pWnT_ + dpN * 64, args.dimN, args.dimE, args.dimN, dpN, zWn);
    }

    __aicore__ __attribute__((always_inline)) int32_t LoadGraphAndWeights(
        const MeExecArgs& args, int32_t nLo, int32_t myN, int32_t dpN, int32_t dpE,
        int16_t* myE, uint8_t* myR, uint8_t* mySc)
    {
        int32_t eiTot = 2 * args.numEdges;
        int32_t eiPad = (eiTot + 7) & ~7;
        copy_gm_to_ubuf_align_b32(pEi_, const_cast<__gm__ int32_t*>((__gm__ const int32_t*)args.gmEi),
                                  0, 1, static_cast<uint32_t>(eiTot * 4), 0,
                                  static_cast<uint8_t>(eiPad - eiTot), 0, 0);
        float zeroVal = 0.0f;
        MeDma::MaskAll();
        vector_dup(pAgg64_, zeroVal, static_cast<uint8_t>(myN), 1, 1, 8, 8);
        MePipeSync::Mte2ToS();
        int32_t me = MeFilterIncomingEdges(pEi_ + args.numEdges, args.numEdges, nLo, myN, myE, myR, 512);
        for (int32_t i = 0; i < me; ++i) {
            mySc[i] = static_cast<uint8_t>(pEi_[myE[i]]);
        }
        LoadBiasPadded(pBe_, (__gm__ const float*)args.gmBe, args.dimE, dpE);
        LoadBiasPadded(pBn_, (__gm__ const float*)args.gmBn, args.dimN, dpN);
        int32_t nTot = args.numNodes * args.dimN;
        int32_t nPad = (nTot + 7) & ~7;
        FetchAligned(pStg_, (__gm__ const float*)args.gmNode, nTot, nPad);
        pStg_[nPad] = 0.0f;
        MePipeSync::SToV();
        PackRowsTo64(pNode64_, args.numNodes, args.dimN, static_cast<uint32_t>(nPad * 4));
        LoadWeightMatrices(args, dpN, dpE, me > 0);
        return me;
    }

    __aicore__ __attribute__((always_inline)) void GatherEdgeAttr64(
        const MeExecArgs& args, int32_t dpE, uint32_t zEa, const int16_t* myE, int32_t off, int32_t cur)
    {
        if (args.dimE == dpE) {
            float zeroVal = 0.0f;
            MeDma::MaskAll();
            vector_dup(pEa64_, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 8);
            MePipeSync::VToMte2();
            auto* gea = (__gm__ const float*)args.gmEa;
            for (int32_t i = 0; i < cur; ++i) {
                MeDma::Fetch(pEa64_ + i * 64, gea + static_cast<int64_t>(myE[off + i]) * args.dimE,
                             static_cast<uint16_t>(args.dimE >> 3));
            }
            MePipeSync::Mte2ToV();
            return;
        }
        MePipeSync::VToS();
        float zEaF = static_cast<float>(static_cast<int32_t>(zEa));
        for (int32_t k = 0; k < 64; ++k) {
            pScr0_[k] = (k < args.dimE) ? static_cast<float>(k * 4) : zEaF;
        }
        MePipeSync::SToV();
        for (int32_t i = 0; i < cur; ++i) {
            float baseF = static_cast<float>(myE[off + i] * args.dimE * 4);
            MeDma::MaskLow(args.dimE);
            vadds(pScr1_, pScr0_, baseF, 1, 1, 1, 8, 8);
            if (args.dimE < 64) {
                pipe_barrier(PIPE_V);
                set_mask_norm();
                set_vector_mask(0, ~((1ULL << args.dimE) - 1ULL));
                vector_dup(pScr1_, zEaF, 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            MeDma::MaskAll();
            vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(pOff_ + i * 64), pScr1_, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        MeDma::MaskAll();
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pEa64_), pOff_,
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pStg_)), 8, static_cast<uint8_t>(cur));
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) void ProcessEdgeChunk(
        const MeExecArgs& args, int32_t dpE, uint32_t zEa,
        const int16_t* myE, const uint8_t* myR, const uint8_t* mySc, int32_t off, int32_t cur, int32_t me)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        uint8_t dpeBlk = static_cast<uint8_t>(dpE >> 3);
        float zeroVal = 0.0f;
        GatherEdgeAttr64(args, dpE, zEa, myE, off, cur);
        MeDma::MaskAll();
        for (int32_t i = 0; i < cur; ++i) {
            vadds(pSrc64_ + i * 64, pNode64_ + static_cast<int32_t>(mySc[off + i]) * 64, zeroVal, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        MatMulRect64(pEo_, pSrc64_, pWeT_, pEa64_, pWeT_ + 2 * dpE * 64, cur, dpE, true);
        MeDma::MaskLow(dpE);
        for (int32_t i = 0; i < cur; ++i) {
            vadd(pEo_ + i * dpE, pEo_ + i * dpE, pPd_ + static_cast<int32_t>(myR[off + i]) * dpE,
                 1, 1, 1, 1, dpeBlk, dpeBlk, dpeBlk);
        }
        pipe_barrier(PIPE_V);
        MeFastActRaw(pEo_, pScr0_, pScr1_, cur * dpE, args.actMode);
        MePipeSync::VToMte3();
        for (int32_t i = 0; i < cur; ++i) {
            __gm__ float* dstRow = geo + static_cast<int64_t>(myE[off + i]) * args.dimE;
            if (args.dimE == dpE) {
                MeDma::Commit(dstRow, pEo_ + i * dpE, static_cast<uint16_t>(args.dimE >> 3));
            } else {
                copy_ubuf_to_gm_align_b32(dstRow, pEo_ + i * dpE, 0, 1,
                                          static_cast<uint32_t>(args.dimE * 4), 0, 0, 0, 0);
            }
        }
        MeAccumDstRows(pAgg64_, pEo_, myR + off, cur, 64, dpE, args.dimE);
        if (off + 16 < me) {
            MePipeSync::Mte3ToV();
        }
    }

    __aicore__ __attribute__((always_inline)) void RunEdgePhase(
        const MeExecArgs& args, int32_t nLo, int32_t myN, int32_t dpE,
        const int16_t* myE, const uint8_t* myR, const uint8_t* mySc, int32_t me)
    {
        uint32_t zEa = 0u;
        if (args.dimE != dpE) {
            MePipeSync::VToMte2();
            int32_t eaTot = args.numEdges * args.dimE;
            int32_t eaPad = (eaTot + 7) & ~7;
            FetchAligned(pStg_, (__gm__ const float*)args.gmEa, eaTot, eaPad);
            pStg_[eaPad] = 0.0f;
            MePipeSync::SToV();
            zEa = static_cast<uint32_t>(eaPad * 4);
        }
        MatMulRect64(pPd_, pNode64_ + nLo * 64, pWeT_ + dpE * 64, nullptr, nullptr, myN, dpE, false);
        uint8_t dpeBlk = static_cast<uint8_t>(dpE >> 3);
        MeDma::MaskLow(dpE);
        vadd(pPd_, pPd_, pBe_, static_cast<uint8_t>(myN), 1, 1, 1, dpeBlk, dpeBlk, 0);
        pipe_barrier(PIPE_V);
        for (int32_t off = 0; off < me; off += 16) {
            int32_t cur = (off + 16 <= me) ? 16 : (me - off);
            ProcessEdgeChunk(args, dpE, zEa, myE, myR, mySc, off, cur, me);
        }
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodePhase(
        const MeExecArgs& args, int32_t nLo, int32_t myN, int32_t dpN, bool hasEdges)
    {
        MatMulRect64(pNo_, pNode64_ + nLo * 64, pWnT_, pAgg64_, pWnT_ + dpN * 64, myN, dpN, hasEdges);
        uint8_t dpnBlk = static_cast<uint8_t>(dpN >> 3);
        MeDma::MaskLow(dpN);
        vadd(pNo_, pNo_, pBn_, static_cast<uint8_t>(myN), 1, 1, 1, dpnBlk, dpnBlk, 0);
        pipe_barrier(PIPE_V);
        MeFastActRaw(pNo_, pScr0_, pScr1_, myN * dpN, args.actMode);
        if (args.useRes != 0) {
            MeDma::MaskLow(args.dimN);
            for (int32_t r = 0; r < myN; ++r) {
                vadd(pNo_ + r * dpN, pNo_ + r * dpN, pNode64_ + (nLo + r) * 64, 1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }
        MePipeSync::VToMte3();
        auto* gno = (__gm__ float*)args.gmNout;
        if (args.dimN == dpN) {
            MeDma::Commit(gno + static_cast<int64_t>(nLo) * args.dimN,
                          pNo_, static_cast<uint16_t>((myN * args.dimN) >> 3));
        } else {
            for (int32_t r = 0; r < myN; ++r) {
                copy_ubuf_to_gm_align_b32(gno + static_cast<int64_t>(nLo + r) * args.dimN, pNo_ + r * dpN,
                                          0, 1, static_cast<uint32_t>(args.dimN * 4), 0, 0, 0, 0);
            }
        }
        pipe_barrier(PIPE_MTE3);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbNode64_, tbWeT_, tbWnT_, tbProd_, tbStg_, tbOff_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbBe_, tbBn_, tbEi_, tbPd_, tbAgg64_, tbNo_, tbEa64_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbSrc64_, tbEo_, tbScr0_, tbScr1_;
    __ubuf__ float* pNode64_;
    __ubuf__ float* pWeT_;
    __ubuf__ float* pWnT_;
    __ubuf__ float* pProd_;
    __ubuf__ float* pStg_;
    __ubuf__ uint32_t* pOff_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ int32_t* pEi_;
    __ubuf__ float* pPd_;
    __ubuf__ float* pAgg64_;
    __ubuf__ float* pNo_;
    __ubuf__ float* pEa64_;
    __ubuf__ float* pSrc64_;
    __ubuf__ float* pEo_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
};

#endif

}

#endif
