/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_MICRO_H
#define KUNIT_SG_MICRO_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
__aicore__ static inline void ExecuteMicroMatmul(
    __gm__ float* pA, __gm__ float* pB, __gm__ float* pC,
    int32_t tm, int32_t mDim, int32_t nDim, int32_t kDim, bool tA, bool tB)
{
    __cbuf__ float* l1A = SgCubeArena::MicroA1();
    __cbuf__ float* l1B = SgCubeArena::MicroB1();
    __ca__ float* l0A = SgCubeArena::L0A(0);
    __cb__ float* l0B = SgCubeArena::L0B(0);
    __cc__ float* l0C = SgCubeArena::L0C(0);

    IssueNd2NzF32(l1A, pA, tA ? kDim : tm, tA ? tm : kDim, tA ? mDim : kDim, tA ? kDim : tm);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    IssueNd2NzF32(l1B, pB, tB ? nDim : kDim, tB ? kDim : nDim, tB ? kDim : nDim, tB ? nDim : kDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    LoadCaF32(l0A, l1A, tm, kDim, tA);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);
    LoadCbF32(l0B, l1B, kDim, nDim, tB);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);

    mad(l0C, l0A, l0B, static_cast<uint16_t>(tm), static_cast<uint16_t>(kDim),
        static_cast<uint16_t>(nDim), 0, false, 0, true);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    StoreFixpipeF32(pC, l0C, nDim, tm, nDim, tm);
}

__aicore__ static inline void RunMicroOneshotCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t mSplit = cfg.p0;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    if (mSplit <= 0 || cid >= cfg.batch * mSplit) {
        return;
    }
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    const int32_t tm = SafeDiv32(cfg.m, mSplit);
    const int32_t bId = SafeDiv32(cid, mSplit);
    const int32_t m0 = (cid - bId * mSplit) * tm;
    const int64_t aOff = static_cast<int64_t>(bId) * cfg.m * cfg.k +
                         (tA ? static_cast<int64_t>(m0) : static_cast<int64_t>(m0) * cfg.k);
    __gm__ float* pA = reinterpret_cast<__gm__ float*>(rawA) + aOff;
    __gm__ float* pB = reinterpret_cast<__gm__ float*>(rawB) + static_cast<int64_t>(bId) * cfg.k * cfg.n;
    __gm__ float* pC = reinterpret_cast<__gm__ float*>(rawC) +
                       static_cast<int64_t>(bId) * cfg.m * cfg.n + static_cast<int64_t>(m0) * cfg.n;

    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix((1ULL << 16) | static_cast<uint64_t>(tA ? cfg.k : tm));
    if (!tB) {
        set_fmatrix_b((1ULL << 16) | static_cast<uint64_t>(cfg.k));
    }
    ExecuteMicroMatmul(pA, pB, pC, tm, cfg.m, cfg.n, cfg.k, tA, tB);
}
#endif

}

#endif
