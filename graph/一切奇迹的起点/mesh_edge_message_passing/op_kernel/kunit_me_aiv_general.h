/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIV_GENERAL_H
#define KUNIT_ME_AIV_GENERAL_H

#include "kunit_me_vec_prim.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

class MeGeneralStreamAiv {
public:
    __aicore__ inline void Run(const MeExecArgs& args)
    {
        int32_t vid = static_cast<int32_t>(get_block_idx()) * 2 + static_cast<int32_t>(get_subblockid());
        int32_t groups = static_cast<int32_t>(get_block_num()) * 2;
        if (get_block_num() == 1) {
            if (get_subblockid() != 0) {
                return;
            }
            vid = 0;
            groups = 1;
        }
        int32_t nLo = 0;
        int32_t nHi = 0;
        MeSplitRange(args.numNodes, vid, groups, nLo, nHi);
        int32_t maxD = (args.dimN > args.dimE) ? args.dimN : args.dimE;
        if (nLo >= nHi || maxD > 1024) {
            return;
        }
        InitBuffers();
        for (int32_t n = nLo; n < nHi; ++n) {
            ProcessSingleNode(args, n);
        }
    }

private:
    __aicore__ __attribute__((always_inline)) void InitBuffers()
    {
        pipe_.InitBuffer(tbRowA_, 4096);
        pipe_.InitBuffer(tbRowB_, 4096);
        pipe_.InitBuffer(tbRowC_, 4096);
        pipe_.InitBuffer(tbAcc_, 4096);
        pipe_.InitBuffer(tbOut_, 4096);
        pipe_.InitBuffer(tbW_, 4096);
        pipe_.InitBuffer(tbIdx_, 4096);
        pipe_.InitBuffer(tbBias_, 4096);
        pA_ = (__ubuf__ float*)tbRowA_.Get<float>().GetPhyAddr();
        pB_ = (__ubuf__ float*)tbRowB_.Get<float>().GetPhyAddr();
        pC_ = (__ubuf__ float*)tbRowC_.Get<float>().GetPhyAddr();
        pAcc_ = (__ubuf__ float*)tbAcc_.Get<float>().GetPhyAddr();
        pOut_ = (__ubuf__ float*)tbOut_.Get<float>().GetPhyAddr();
        pW_ = (__ubuf__ float*)tbW_.Get<float>().GetPhyAddr();
        pIdx_ = (__ubuf__ int32_t*)tbIdx_.Get<int32_t>().GetPhyAddr();
        pBi_ = (__ubuf__ float*)tbBias_.Get<float>().GetPhyAddr();
    }

    __aicore__ __attribute__((always_inline)) void AccumLinearRows(
        const __ubuf__ float* vec, const __gm__ float* gmWeight, int32_t rowStart, int32_t kDim, int32_t outDim)
    {
        for (int32_t k = 0; k < kDim; ++k) {
            float xv = vec[k];
            MeLoadF32Ub(pW_, gmWeight + static_cast<int64_t>(rowStart + k) * outDim, outDim);
            for (int32_t c = 0; c < outDim; ++c) {
                pOut_[c] += xv * pW_[c];
            }
        }
    }

    __aicore__ __attribute__((always_inline)) void ProcessIncomingEdge(
        const MeExecArgs& args, int32_t eid, int32_t sc)
    {
        MeLoadF32Ub(pA_, (__gm__ const float*)args.gmNode + static_cast<int64_t>(sc) * args.dimN, args.dimN);
        MeLoadF32Ub(pC_, (__gm__ const float*)args.gmEa + static_cast<int64_t>(eid) * args.dimE, args.dimE);
        for (int32_t c = 0; c < args.dimE; ++c) {
            pOut_[c] = pBi_[c];
        }
        auto* gWe = (__gm__ const float*)args.gmWe;
        AccumLinearRows(pA_, gWe, 0, args.dimN, args.dimE);
        AccumLinearRows(pB_, gWe, args.dimN, args.dimN, args.dimE);
        AccumLinearRows(pC_, gWe, 2 * args.dimN, args.dimE, args.dimE);
        MePipeSync::SToV();
        MeFastActRaw(pOut_, pA_, pC_, args.dimE, args.actMode);
        MePipeSync::VToS();
        for (int32_t c = 0; c < args.dimE; ++c) {
            pAcc_[c] += pOut_[c];
        }
        MeStoreF32Ub((__gm__ float*)args.gmEout + static_cast<int64_t>(eid) * args.dimE, pOut_, args.dimE);
    }

    __aicore__ __attribute__((always_inline)) void ProcessSingleNode(const MeExecArgs& args, int32_t nodeId)
    {
        for (int32_t c = 0; c < args.dimE; ++c) {
            pAcc_[c] = 0.0f;
        }
        MeLoadF32Ub(pB_, (__gm__ const float*)args.gmNode + static_cast<int64_t>(nodeId) * args.dimN, args.dimN);
        MeLoadF32Ub(pBi_, (__gm__ const float*)args.gmBe, args.dimE);
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        for (int32_t e0 = 0; e0 < args.numEdges; e0 += 512) {
            int32_t ec = (e0 + 512 <= args.numEdges) ? 512 : (args.numEdges - e0);
            int32_t ecPad = (ec + 7) & ~7;
            copy_gm_to_ubuf_align_b32(pIdx_, const_cast<__gm__ int32_t*>(gei + e0),
                                      0, 1, static_cast<uint32_t>(ec * 4), 0, static_cast<uint8_t>(ecPad - ec), 0, 0);
            copy_gm_to_ubuf_align_b32(pIdx_ + 512, const_cast<__gm__ int32_t*>(gei + args.numEdges + e0),
                                      0, 1, static_cast<uint32_t>(ec * 4), 0, static_cast<uint8_t>(ecPad - ec), 0, 0);
            MePipeSync::Mte2ToS();
            for (int32_t j = 0; j < ec; ++j) {
                if (pIdx_[512 + j] == nodeId) {
                    ProcessIncomingEdge(args, e0 + j, pIdx_[j]);
                }
            }
        }
        MeLoadF32Ub(pBi_, (__gm__ const float*)args.gmBn, args.dimN);
        for (int32_t c = 0; c < args.dimN; ++c) {
            pOut_[c] = pBi_[c];
        }
        auto* gWn = (__gm__ const float*)args.gmWn;
        AccumLinearRows(pB_, gWn, 0, args.dimN, args.dimN);
        AccumLinearRows(pAcc_, gWn, args.dimN, args.dimE, args.dimN);
        MePipeSync::SToV();
        MeFastActRaw(pOut_, pA_, pC_, args.dimN, args.actMode);
        MePipeSync::VToS();
        if (args.useRes != 0) {
            for (int32_t c = 0; c < args.dimN; ++c) {
                pOut_[c] += pB_[c];
            }
        }
        MeStoreF32Ub((__gm__ float*)args.gmNout + static_cast<int64_t>(nodeId) * args.dimN, pOut_, args.dimN);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbRowA_, tbRowB_, tbRowC_, tbAcc_, tbOut_, tbW_, tbIdx_, tbBias_;
    __ubuf__ float* pA_;
    __ubuf__ float* pB_;
    __ubuf__ float* pC_;
    __ubuf__ float* pAcc_;
    __ubuf__ float* pOut_;
    __ubuf__ float* pW_;
    __ubuf__ int32_t* pIdx_;
    __ubuf__ float* pBi_;
};

#endif

}

#endif
