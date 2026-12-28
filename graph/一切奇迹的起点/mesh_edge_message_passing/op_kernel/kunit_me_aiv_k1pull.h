/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_K1PULL_H
#define KUNIT_ME_AIV_K1PULL_H

#include "kunit_me_vec_prim.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeK1TpPullAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args)
    {
        InitBuffers();
        const int32_t sub = static_cast<int32_t>(get_subblockid());
        int32_t eLo = 0;
        int32_t eHi = 0;
        int32_t nLo = 0;
        int32_t nHi = 0;
        MeSplitBlkShift(args.numEdges, 4, args.blkId, args.numAic, eLo, eHi);
        MeSplitBlkShift(args.numNodes, 4, args.blkId, args.numAic, nLo, nHi);
        const int32_t eh = (eHi - eLo) >> 1;
        const int32_t veLo = eLo + ((sub != 0) ? eh : 0);
        const int32_t veN = (sub != 0) ? (eHi - eLo - eh) : eh;
        const int32_t nh = (nHi - nLo) >> 1;
        const int32_t vnLo = nLo + ((sub != 0) ? nh : 0);
        const int32_t vnN = (sub != 0) ? (nHi - nLo - nh) : nh;

        int32_t nhit = PreloadAndFilter(args, vnLo, vnN);
        ActivateEdges(args, veLo, veN);
        PullAggregate(args, vnLo, vnN, nhit);
        FinalizeNodes(args, vnLo, vnN);
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbBe_, 256);
        pipe_.InitBuffer(tbBn_, 256);
        pipe_.InitBuffer(tbMask_, 2048);
        pipe_.InitBuffer(tbMax_, 1024);
        pipe_.InitBuffer(tbDst_, 8192);
        pipe_.InitBuffer(tbHitE_, 8192);
        pipe_.InitBuffer(tbHitD_, 8192);
        pipe_.InitBuffer(tbStg_, 16384);
        pipe_.InitBuffer(tbScr0_, 16384);
        pipe_.InitBuffer(tbScr1_, 16384);
        pipe_.InitBuffer(tbAgg_, 16384);
        pipe_.InitBuffer(tbRes_, 16384);
        pipe_.InitBuffer(tbWgt_, 32768);
        pBe_ = (__ubuf__ float*)tbBe_.Get<float>().GetPhyAddr();
        pBn_ = (__ubuf__ float*)tbBn_.Get<float>().GetPhyAddr();
        pMask_ = (__ubuf__ uint64_t*)tbMask_.Get<uint64_t>().GetPhyAddr();
        pMax_ = (__ubuf__ float*)tbMax_.Get<float>().GetPhyAddr();
        pDst_ = (__ubuf__ int32_t*)tbDst_.Get<int32_t>().GetPhyAddr();
        pHE_ = (__ubuf__ int32_t*)tbHitE_.Get<int32_t>().GetPhyAddr();
        pHD_ = (__ubuf__ int32_t*)tbHitD_.Get<int32_t>().GetPhyAddr();
        pStg_ = (__ubuf__ float*)tbStg_.Get<float>().GetPhyAddr();
        pScr0_ = (__ubuf__ float*)tbScr0_.Get<float>().GetPhyAddr();
        pScr1_ = (__ubuf__ float*)tbScr1_.Get<float>().GetPhyAddr();
        pAgg_ = (__ubuf__ float*)tbAgg_.Get<float>().GetPhyAddr();
        pRes_ = (__ubuf__ float*)tbRes_.Get<float>().GetPhyAddr();
        pWgt_ = (__ubuf__ float*)tbWgt_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) int32_t PreloadAndFilter(
        const MeExecArgs& args, int32_t vnLo, int32_t vnN)
    {
        auto* gn = (__gm__ const float*)args.gmNode;
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        if (vnN > 0) {
            float zeroVal = 0.0f;
            MeDma::MaskAll();
            vector_dup(pAgg_, zeroVal, static_cast<uint8_t>(vnN), 1, 1, 8, 8);
        }
        MeDma::Fetch(pBe_, (__gm__ const float*)args.gmBe, 8);
        MeDma::Fetch(pBn_, (__gm__ const float*)args.gmBn, 8);
        MeDma::Fetch(pDst_, gei + args.numEdges, static_cast<uint16_t>(args.numEdges >> 3));
        if (vnN > 0) {
            MeDma::Fetch(pRes_, gn + static_cast<int64_t>(vnLo) * 64, static_cast<uint16_t>(vnN * 8));
            MeDma::Fetch(pWgt_, (__gm__ const float*)args.gmWn, 1024);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        int32_t nhit = 0;
        if (vnN > 0) {
            nhit = MeFilterIncomingEdges(pDst_, args.numEdges, vnLo, vnN, pHE_, pHD_, 2048);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (vnN > 0) {
            MeDma::MaskAll();
            for (int32_t c = 0; c < 2; ++c) {
                vabs(pScr0_, pWgt_ + c * 4096, 64, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vcmax(pMax_ + c * 64, pScr0_, 64, 1, 1, 8, Order_t::ONLY_VALUE);
                pipe_barrier(PIPE_V);
            }
            vcmax(pMax_, pMax_, 2, 1, 1, 8, Order_t::ONLY_VALUE);
            MePipeSync::VToS();
        }
        return nhit;
    }

    __aicore__ __attribute__((always_inline)) void ActivateEdges(
        const MeExecArgs& args, int32_t veLo, int32_t veN)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        AscendC::CrossCoreWaitFlag(12);
        if (veN > 0) {
            MeDma::Fetch(pStg_, geo + static_cast<int64_t>(veLo) * 64, static_cast<uint16_t>(veN * 8));
            MePipeSync::Mte2ToV();
            MeDma::MaskAll();
            vadd(pStg_, pStg_, pBe_, static_cast<uint8_t>(veN), 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            MeFastActRaw(pStg_, pScr0_, pScr1_, veN * 64, args.actMode);
            MePipeSync::VToMte3();
            MeDma::Commit(geo + static_cast<int64_t>(veLo) * 64, pStg_, static_cast<uint16_t>(veN * 8));
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(13);
        AscendC::CrossCoreWaitFlag(13);
    }

    __aicore__ __attribute__((always_inline)) void PullAggregate(
        const MeExecArgs& args, int32_t vnLo, int32_t vnN, int32_t nhit)
    {
        auto* geo = (__gm__ float*)args.gmEout;
        auto* gno = (__gm__ float*)args.gmNout;
        if (vnN > 0) {
            for (int32_t base = 0; base < nhit; base += 64) {
                int32_t nb = (base + 64 <= nhit) ? 64 : (nhit - base);
                if (base > 0) {
                    MePipeSync::VToMte2();
                }
                for (int32_t j = 0; j < nb; ++j) {
                    MeDma::Fetch(pStg_ + j * 64, geo + static_cast<int64_t>(pHE_[base + j]) * 64, 8);
                }
                MePipeSync::Mte2ToV();
                MeAccumDstRows(pAgg_, pStg_, pHD_ + base, nb, 64, 64, 64);
            }
            MePipeSync::VToMte3();
            MeDma::Commit(gno + static_cast<int64_t>(vnLo) * 64, pAgg_, static_cast<uint16_t>(vnN * 8));
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(14);
    }

    __aicore__ __attribute__((always_inline)) static float Dot64Strided(
        const __ubuf__ float* vec, const __ubuf__ float* col)
    {
        float acc = 0.0f;
        for (int32_t k = 0; k < 64; k += 4) {
            acc += vec[k + 0] * col[(k + 0) * 64];
            acc += vec[k + 1] * col[(k + 1) * 64];
            acc += vec[k + 2] * col[(k + 2) * 64];
            acc += vec[k + 3] * col[(k + 3) * 64];
        }
        return acc;
    }

    __aicore__ __attribute__((always_inline)) void RepairNodeNearZero(int32_t vnN, int32_t actMode)
    {
        vabs(pScr0_, pStg_, static_cast<uint8_t>(vnN), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(pMax_, pScr0_, static_cast<uint8_t>(vnN), 1, 1, 8, Order_t::ONLY_VALUE);
        MePipeSync::VToS();
        bool anyRow = false;
        for (int32_t r = 0; r < vnN; ++r) {
            float rmax = pMax_[r];
            if (rmax > 25.0f) {
                anyRow = true;
                float tolR = rmax * 0.0012f;
                if (actMode != 0 && tolR > 9.5f) {
                    tolR = 9.5f;
                }
                MeDma::MaskAll();
                vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(pMask_ + r * 4),
                          pScr0_ + r * 64, tolR, 1, 1, 1, 8, 8);
            } else {
                pMask_[r * 4] = 0ULL;
            }
        }
        if (!anyRow) {
            return;
        }
        MePipeSync::VToS();
        bool touched = false;
        for (int32_t r = 0; r < vnN; ++r) {
            uint64_t bits = pMask_[r * 4];
            if (bits == 0ULL) {
                continue;
            }
            touched = true;
            while (bits != 0ULL) {
                int32_t c = __builtin_ctzll(bits);
                bits &= (bits - 1ULL);
                float acc = Dot64Strided(pRes_ + r * 64, pWgt_ + c) +
                            Dot64Strided(pAgg_ + r * 64, pWgt_ + 4096 + c);
                pStg_[r * 64 + c] = acc + pBn_[c];
            }
        }
        if (touched) {
            MePipeSync::SToV();
        }
    }

    __aicore__ __attribute__((always_inline)) void FinalizeNodes(
        const MeExecArgs& args, int32_t vnLo, int32_t vnN)
    {
        auto* gno = (__gm__ float*)args.gmNout;
        AscendC::CrossCoreWaitFlag(15);
        if (vnN <= 0) {
            return;
        }
        MeDma::Fetch(pStg_, gno + static_cast<int64_t>(vnLo) * 64, static_cast<uint16_t>(vnN * 8));
        MePipeSync::Mte2ToV();
        MeDma::MaskAll();
        vadd(pStg_, pStg_, pBn_, static_cast<uint8_t>(vnN), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        RepairNodeNearZero(vnN, args.actMode);
        MeFastActRaw(pStg_, pScr0_, pScr1_, vnN * 64, args.actMode);
        if (args.useRes != 0) {
            MeDma::MaskAll();
            vadd(pStg_, pStg_, pRes_, static_cast<uint8_t>(vnN), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        MePipeSync::VToMte3();
        MeDma::Commit(gno + static_cast<int64_t>(vnLo) * 64, pStg_, static_cast<uint16_t>(vnN * 8));
        pipe_barrier(PIPE_MTE3);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbBe_, tbBn_, tbMask_, tbMax_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbDst_, tbHitE_, tbHitD_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbStg_, tbScr0_, tbScr1_, tbAgg_, tbRes_, tbWgt_;
    __ubuf__ float* pBe_;
    __ubuf__ float* pBn_;
    __ubuf__ uint64_t* pMask_;
    __ubuf__ float* pMax_;
    __ubuf__ int32_t* pDst_;
    __ubuf__ int32_t* pHE_;
    __ubuf__ int32_t* pHD_;
    __ubuf__ float* pStg_;
    __ubuf__ float* pScr0_;
    __ubuf__ float* pScr1_;
    __ubuf__ float* pAgg_;
    __ubuf__ float* pRes_;
    __ubuf__ float* pWgt_;
};

#endif

}

#endif
