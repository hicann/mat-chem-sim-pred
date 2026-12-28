/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_LS82_COMMON_H
#define MESH_MP_LS82_COMMON_H

#include "mesh_mp_vec_mm.h"

namespace ls82_common {

struct GmArgs {
    __gm__ const float* node;
    __gm__ const int32_t* ei;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* be;
    __gm__ const float* wn;
    __gm__ const float* bn;
    __gm__ float* no;
    __gm__ float* eo;
};

struct NodeRangeCfg {
    int32_t vNodes;
    int32_t vEdges;
    int32_t act;
    int32_t vRes;
    int32_t nLo;
    int32_t nHi;
    int32_t cntN;
};

static __aicore__ inline int32_t SafeDiv32(int32_t num, int32_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

static __aicore__ inline int64_t SafeDiv64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

#ifdef __DAV_C220_VEC__
static __aicore__ inline bool SplitNodeRange(NodeRangeCfg& cfg, int32_t activeAiv)
{
    const int32_t vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    if (activeAiv <= 0 || vWid >= activeAiv) {
        return false;
    }
    cfg.nLo = SafeDiv32(cfg.vNodes * vWid, activeAiv);
    cfg.nHi = SafeDiv32(cfg.vNodes * (vWid + 1), activeAiv);
    cfg.cntN = cfg.nHi - cfg.nLo;
    return (cfg.cntN > 0);
}

static __aicore__ inline void CmpDstRange(__ubuf__ float* dstF, __ubuf__ const int32_t* eiDst,
                                          __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1,
                                          int32_t lo, int32_t hi, uint8_t eRep)
{
    m82_vu::vmk(~0ULL, ~0ULL);
    vconv_s322f32(dstF, const_cast<__ubuf__ int32_t*>(eiDst), eRep, 1, 1, 8, 8);
    m82_vu::bv();
    vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t*>(m0), dstF, static_cast<float>(lo), eRep, 1, 1, 8, 8);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(m1), dstF, static_cast<float>(hi), eRep, 1, 1, 8, 8);
    m82_vu::bv();
}

static __aicore__ inline uint64_t MaskWord(__ubuf__ const uint64_t* m0, __ubuf__ const uint64_t* m1,
                                           int32_t w, int32_t vEdges)
{
    uint64_t mask = m0[w] & m1[w];
    const int32_t rem = vEdges - (w << 6);
    if (rem < 64) {
        mask &= ((1ULL << rem) - 1ULL);
    }
    return mask;
}

template <typename MaskT, typename IdxT, int32_t kShift, uint8_t kStride>
static __aicore__ inline void DualBankScatter(__ubuf__ float* agg0, __ubuf__ float* agg1, __ubuf__ float* src,
                                              const IdxT* loc, int32_t count)
{
    ls82_core::ls82_lmask(1 << kShift);
    MaskT seen0 = static_cast<MaskT>(0);
    MaskT seen1 = static_cast<MaskT>(0);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t r = static_cast<int32_t>(loc[i]);
        const MaskT bit = static_cast<MaskT>(1) << r;
        if ((seen0 & bit) == static_cast<MaskT>(0)) {
            seen0 |= bit;
            m82_vu::a3(1, 1, 1, 1, kStride, kStride, kStride,
                       agg0 + (r << kShift), src + (i << kShift), agg0 + (r << kShift));
        } else if ((seen1 & bit) == static_cast<MaskT>(0)) {
            seen1 |= bit;
            m82_vu::a3(1, 1, 1, 1, kStride, kStride, kStride,
                       agg1 + (r << kShift), src + (i << kShift), agg1 + (r << kShift));
        } else {
            m82_vu::bv();
            seen0 = bit;
            seen1 = static_cast<MaskT>(0);
            m82_vu::a3(1, 1, 1, 1, kStride, kStride, kStride,
                       agg0 + (r << kShift), src + (i << kShift), agg0 + (r << kShift));
        }
    }
    m82_vu::bv();
}
#endif

}  // namespace ls82_common

#endif  // MESH_MP_LS82_COMMON_H
