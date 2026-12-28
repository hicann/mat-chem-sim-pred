/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_MICRO_H
#define MESH_MP_D16_MICRO_H

#include "mesh_mp_ls82_common.h"

namespace ls82_d16_micro_detail {

#ifdef __DAV_C220_VEC__
struct VecCtx {
    ls82_common::GmArgs gm;
    int32_t vNodes;
    int32_t vEdges;
    int32_t vRes;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ int32_t* uIdx;
    __ubuf__ float* ubWe0T;
    __ubuf__ float* ubWe1T;
    __ubuf__ float* ubWe2T;
    __ubuf__ float* ubWn0T;
    __ubuf__ float* ubWn1T;
    __ubuf__ float* uAg;
    __ubuf__ float* ubTmpE;
    __ubuf__ float* uNo;
    __ubuf__ float* uNd;
    __ubuf__ float* uEa;
    __ubuf__ float* ubAllProj;
    __ubuf__ float* ubDupN;
    __ubuf__ float* ubDupE;
    __ubuf__ float* ubRed;
    __ubuf__ float* ubRawWe;
    __ubuf__ float* ubRawWn;
    __ubuf__ float* ubProd;
};

static __aicore__ inline void VecInitUb(VecCtx& v)
{
    v.uBe = ls82_core::ls82_ubp<float>(0);
    v.uBn = ls82_core::ls82_ubp<float>(64);
    v.uIdx = ls82_core::ls82_ubp<int32_t>(128);
    v.ubWe0T = ls82_core::ls82_ubp<float>(256);
    v.ubWe1T = ls82_core::ls82_ubp<float>(512);
    v.ubWe2T = ls82_core::ls82_ubp<float>(768);
    v.ubWn0T = ls82_core::ls82_ubp<float>(1024);
    v.ubWn1T = ls82_core::ls82_ubp<float>(1280);
    v.uAg = ls82_core::ls82_ubp<float>(1536);
    v.ubTmpE = ls82_core::ls82_ubp<float>(1792);
    v.uNo = ls82_core::ls82_ubp<float>(2048);
    v.uNd = ls82_core::ls82_ubp<float>(2304);
    v.uEa = ls82_core::ls82_ubp<float>(2560);
    v.ubAllProj = ls82_core::ls82_ubp<float>(2816);
    v.ubDupN = ls82_core::ls82_ubp<float>(4096);
    v.ubDupE = ls82_core::ls82_ubp<float>(5120);
    v.ubRed = ls82_core::ls82_ubp<float>(6144);
    v.ubRawWe = ls82_core::ls82_ubp<float>(20480);
    v.ubRawWn = ls82_core::ls82_ubp<float>(21248);
    v.ubProd = ls82_core::ls82_ubp<float>(20480);
}

static __aicore__ inline void VecLoadAndProjAll(const VecCtx& v)
{
    m82_vu::ld(1, static_cast<uint16_t>(v.vNodes * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.node), v.uNd);
    m82_vu::ld(1, static_cast<uint16_t>(v.vEdges * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea), v.uEa);
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    m82_vu::ld(1, 96, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we), v.ubRawWe);
    m82_vu::ld(1, 64, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn), v.ubRawWn);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, 2 * v.vEdges);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID1);
    ls82_core::ls82_zfill(v.uAg, v.vNodes << 4);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);

    ls82_core::ls82_tr5x16();
    ls82_core::ls82_t16to64(v.ubDupN, v.uNd, v.vNodes);
    ls82_core::ls82_t16to64(v.ubDupE, v.uEa, v.vEdges);

    m82_vu::vmk(~0ULL, ~0ULL);
    const int32_t oDst = v.vNodes;
    const int32_t oNod = v.vNodes << 1;
    const int32_t oPea = v.vNodes * 3;
    const int32_t totR = oPea + v.vEdges;
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < v.vNodes; ++r) {
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDupN + (r << 6), v.ubWe0T, v.ubProd + (r << 8));
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDupN + (r << 6), v.ubWe1T, v.ubProd + ((oDst + r) << 8));
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDupN + (r << 6), v.ubWn0T, v.ubProd + ((oNod + r) << 8));
    }
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < v.vEdges; ++r) {
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDupE + (r << 6), v.ubWe2T, v.ubProd + ((oPea + r) << 8));
    }
    m82_vu::bv();
    if (totR <= 63) {
        vcgadd(v.ubRed, v.ubProd, static_cast<uint8_t>(totR << 2), 1, 1, 8);
    } else {
        vcgadd(v.ubRed, v.ubProd, 128, 1, 1, 8);
        vcgadd(v.ubRed + 1024, v.ubProd + 8192, static_cast<uint8_t>((totR - 32) << 2), 1, 1, 8);
    }
    m82_vu::bv();
    vcpadd(v.ubAllProj, v.ubRed, static_cast<uint8_t>((totR + 1) >> 1), 1, 1, 8);
    m82_vu::bv();
}

static __aicore__ inline void VecEdgeUpdateAndAgg(const VecCtx& v)
{
    const int32_t oDst = v.vNodes;
    const int32_t oNod = v.vNodes << 1;
    const int32_t oPea = v.vNodes * 3;
    __ubuf__ float* uPs = v.ubAllProj;
    __ubuf__ float* uPd = v.ubAllProj + (oDst << 4);
    __ubuf__ float* ubPnod = v.ubAllProj + (oNod << 4);
    __ubuf__ float* uEo = v.ubAllProj + (oPea << 4);

    ls82_core::ls82_lmask(16);
    m82_vu::a3(static_cast<uint8_t>(v.vNodes), 1, 1, 1, 2, 2, 0, uPd, v.uBe, uPd);
    m82_vu::a3b(static_cast<uint8_t>(v.vNodes), 1, 1, 1, 2, 2, 0, ubPnod, v.uBn, ubPnod);

    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID1);
    __ubuf__ const int32_t* eiSrc = v.uIdx;
    __ubuf__ const int32_t* eiDst = v.uIdx + v.vEdges;
    for (int32_t e = 0; e < v.vEdges; ++e) {
        m82_vu::a3(1, 1, 1, 1, 2, 2, 2, uPs + (eiSrc[e] << 4), uPd + (eiDst[e] << 4), v.ubTmpE + (e << 4));
    }
    m82_vu::bv();
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(uEo, uEo, v.ubTmpE, v.vEdges << 4);
    m82_vu::bv();
    m82_vu::rlb(static_cast<uint8_t>((v.vEdges * 16 + 63) >> 6), 1, 1, 8, 8, uEo, uEo);
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID1);
    m82_vu::st(1, static_cast<uint16_t>(v.vEdges * 2), 0, 0, 0, uEo, v.gm.eo);

    ls82_core::ls82_lmask(16);
    uint32_t live = 0U;
    for (int32_t e = 0; e < v.vEdges; ++e) {
        const int32_t d = eiDst[e];
        const uint32_t bit = 1U << d;
        if ((live & bit) != 0U) {
            m82_vu::bv();
            live = 0U;
        }
        live |= bit;
        m82_vu::a3(1, 1, 1, 1, 2, 2, 2, v.uAg + (d << 4), uEo + (e << 4), v.uAg + (d << 4));
    }
    m82_vu::bv();
}

static __aicore__ inline void VecNodeFinalize(const VecCtx& v)
{
    const int32_t oNod = v.vNodes << 1;
    __ubuf__ float* ubPnod = v.ubAllProj + (oNod << 4);
    ls82_core::ls82_t16to64(v.ubDupN, v.uAg, v.vNodes);
    ls82_core::ls82_dot16p(v.uNo, v.ubDupN, v.ubWn1T, nullptr, nullptr, v.ubProd, v.ubRed, v.vNodes);
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(v.uNo, v.uNo, ubPnod, v.vNodes << 4);
    m82_vu::bv();
    m82_vu::rlb(static_cast<uint8_t>((v.vNodes * 16 + 63) >> 6), 1, 1, 8, 8, v.uNo, v.uNo);
    if (v.vRes != 0) {
        ls82_core::ls82_vadd_lin(v.uNo, v.uNo, v.uNd, v.vNodes << 4);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
    m82_vu::st(1, static_cast<uint16_t>(v.vNodes * 2), 0, 0, 0, v.uNo, v.gm.no);
    m82_vu::apb<PIPE_ALL>();
}
#endif

}  // namespace ls82_d16_micro_detail

__aicore__ inline void ls82_d16_micro(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, int32_t vNodes, int32_t vEdges, int32_t vRes)
{
#ifdef __DAV_C220_CUBE__
    return;
#endif
#ifdef __DAV_C220_VEC__
    set_mask_norm();
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    ls82_d16_micro_detail::VecCtx v;
    v.gm = ls82_common::GmArgs{node, ei, ea, we, be, wn, bn, no, eo};
    v.vNodes = vNodes;
    v.vEdges = vEdges;
    v.vRes = vRes;
    ls82_d16_micro_detail::VecInitUb(v);
    ls82_d16_micro_detail::VecLoadAndProjAll(v);
    ls82_d16_micro_detail::VecEdgeUpdateAndAgg(v);
    ls82_d16_micro_detail::VecNodeFinalize(v);
#endif
}

#endif  // MESH_MP_D16_MICRO_H
