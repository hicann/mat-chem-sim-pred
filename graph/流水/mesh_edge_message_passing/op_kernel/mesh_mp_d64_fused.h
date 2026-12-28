/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D64_FUSED_H
#define MESH_MP_D64_FUSED_H

#include "mesh_mp_cube_ops.h"
#include "mesh_mp_vu_act.h"

namespace ls82_w64 {

#ifdef __DAV_C220_CUBE__

struct Ls82Fuse24Cfg {
    __cc__ float* cCe;
    __cbuf__ float* sAs;
    __cbuf__ float* sAd;
    __cbuf__ float* sAe;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWe2;
    __cbuf__ float* sWn0;
    __cbuf__ float* sWn1;
    __cbuf__ float* l1An;
    __ca__ float* l0A0;
    __ca__ float* l0A1;
    __cb__ float* l0B0;
    __cb__ float* l0B1;
    __gm__ const float* node;
    __gm__ const int32_t* ei;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* wn;
    int32_t vEdges;
    int32_t eLo;
    int32_t eLen;
    int32_t nLo;
    int32_t nLen;
    uint16_t ePad;
    uint16_t eMadM;
    uint16_t nPad;
};

static __aicore__ inline void ls82_d64_f24_prep(
    const Ls82Fuse24Cfg& p, int32_t g, __cb__ float* nxtB, event_t evNxt) {
    if (g == 6) {
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
        ls82_mm::ls82_c_ldka(p.l0A1, p.sAd, p.ePad, p.eMadM);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID3);
    } else if (g == 14) {
        m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID2);
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
        ls82_mm::ls82_c_ldka(p.l0A0, p.sAe, p.ePad, p.eMadM);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID2);
    }
    if (g >= 1 && g < 23) {
        m82_vu::wf<PIPE_M, PIPE_MTE1>(evNxt);
        const int32_t ng = g + 1;
        const int32_t nm = ng >> 3;
        __cbuf__ float* wBase = (nm == 0) ? p.sWe0 : ((nm == 1) ? p.sWe1 : p.sWe2);
        ls82_mm::ls82_c_exp1h(nxtB, wBase + (ng & 7) * 512);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(evNxt);
    }
}

static __aicore__ inline void ls82_d64_f24_prefetch(const Ls82Fuse24Cfg& p, int32_t g) {
    if (g == 0) {
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(p.we + 4096), p.sWe1);
        ls82_mm::ls82_c_gathk(p.sAd, p.node, p.ei + p.vEdges + p.eLo, 0, p.eLen, p.ePad);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    } else if (g == 8) {
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(p.we + 8192), p.sWe2);
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            p.sAe, const_cast<__gm__ float*>(p.ea + static_cast<int64_t>(p.eLo) * 64),
            0, 1, p.ePad, 64, 0, 64, p.ePad, 1, 0);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    } else if (g == 16) {
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(p.wn), p.sWn0);
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(p.wn + 4096), p.sWn1);
        if (p.nLen > 0) {
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                p.l1An, const_cast<__gm__ float*>(p.node + static_cast<int64_t>(p.nLo) * 64),
                0, 1, p.nPad, 64, 0, 64, p.nPad, 1, 0);
        }
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    }
}

static __aicore__ inline void ls82_d64_f24_step(
    const Ls82Fuse24Cfg& p, int32_t g, uint32_t kStep, const event_t* ev) {
    const int32_t cs = g & 1;
    const int32_t ns = cs ^ 1;
    __cb__ float* curB = (cs == 0) ? p.l0B0 : p.l0B1;
    __cb__ float* nxtB = (ns == 0) ? p.l0B0 : p.l0B1;
    ls82_d64_f24_prep(p, g, nxtB, ev[ns]);
    if (g == 0) {
        m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID2);
    } else if (g == 8) {
        m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID3);
    } else if (g == 16) {
        m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID2);
    }
    m82_vu::wf<PIPE_MTE1, PIPE_M>(ev[cs]);

    __ca__ float* aBase = ((g >= 8) && (g < 16)) ? p.l0A1 : p.l0A0;
    __ca__ float* aSlice = aBase + static_cast<uint32_t>(g & 7) * kStep;
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        m82_vu::mm_rt<false, false>(p.eMadM, 8, 64, 0, (g == 0 && r == 0), aSlice, curB + r * 1024, p.cCe);
    }
    if (g == 7) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID2);
    }
    m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    ls82_d64_f24_prefetch(p, g);
}

static __aicore__ inline void ls82_d64_f24(const Ls82Fuse24Cfg& p) {
    const uint32_t kStep = (static_cast<uint32_t>(p.eMadM) >> 4) * 128U;
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    ls82_mm::ls82_c_exp1h(p.l0B0, p.sWe0);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    ls82_mm::ls82_c_exp1h(p.l0B1, p.sWe0 + 512);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
    if (p.eLen > 32) {
        ls82_mm::ls82_c_gathk(p.sAs, p.node, p.ei + p.eLo, 32, p.eLen, p.ePad);
    }
    m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    ls82_mm::ls82_c_ldka(p.l0A0, p.sAs, p.ePad, p.eMadM);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID2);

    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    for (int32_t g = 0; g < 24; ++g) {
        ls82_d64_f24_step(p, g, kStep, ev);
    }
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1);
}

#endif

#ifdef __DAV_C220_VEC__

struct Ls82NodeScFixCfg {
    __gm__ float* no;
    __ubuf__ const float* ubNodeMy;
    __ubuf__ float* uAg;
    __ubuf__ float* ubNoMy;
    __ubuf__ const float* uWn;
    __ubuf__ const float* uBn;
    const int32_t* trigLd;
    const uint64_t* trigMasks;
    int64_t nLo;
    int32_t trigCnt;
    int32_t myWaves;
    int32_t act;
    int32_t vRes;
};

template <typename PtrT>
static __aicore__ __attribute__((always_inline)) inline float ls82_d64_nsc_dot(
    const Ls82NodeScFixCfg& a, PtrT nRow, PtrT aRow, int32_t j) {
    float acc = 0.0f;
    __ubuf__ const float* wn0 = a.uWn + j;
    __ubuf__ const float* wn1 = a.uWn + 4096 + j;
    for (int32_t k = 0; k < 64; ++k) {
        acc = nRow[k] * wn0[k * 64] + acc;
    }
    for (int32_t k = 0; k < 64; ++k) {
        acc = aRow[k] * wn1[k * 64] + acc;
    }
    float val = ls82_core::ls82_sact(acc + a.uBn[j], a.act);
    if (a.vRes != 0) {
        val += nRow[j];
    }
    return val;
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nsc_multi(
    const Ls82NodeScFixCfg& a, __ubuf__ const float* nRow, __ubuf__ const float* aRow,
    __ubuf__ float* oRow, uint64_t cm, bool& mte3Done) {
    float sN[64];
    float sA[64];
    float outV[64];
    int32_t outJ[64];
    int32_t nOut = 0;
    for (int32_t k = 0; k < 64; ++k) {
        sN[k] = nRow[k];
        sA[k] = aRow[k];
    }
    while (cm != 0ULL) {
        const int32_t j = ls82_core::ls82_tz64(cm);
        cm &= (cm - 1ULL);
        outJ[nOut] = j;
        outV[nOut] = ls82_d64_nsc_dot(a, static_cast<const float*>(sN), static_cast<const float*>(sA), j);
        nOut++;
    }
    if (!mte3Done) {
        m82_vu::wf<PIPE_MTE3, PIPE_S>(EVENT_ID1);
        mte3Done = true;
    }
    for (int32_t p = 0; p < nOut; ++p) {
        oRow[outJ[p]] = outV[p];
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nscfix(Ls82NodeScFixCfg a) {
    if (a.myWaves == 0) {
        ls82_core::ls82_zfill(a.uAg, a.trigCnt * 64);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID1);
    m82_vu::sf<PIPE_MTE3, PIPE_S>(EVENT_ID1);
    bool mte3Done = false;

    for (int32_t ti = 0; ti < a.trigCnt; ++ti) {
        const int32_t ld = a.trigLd[ti];
        const uint64_t cm = a.trigMasks[ti];
        __ubuf__ const float* nRow = a.ubNodeMy + ld * 64;
        __ubuf__ const float* aRow = a.uAg + ti * 64;
        __ubuf__ float* oRow = a.ubNoMy + ld * 64;
        if ((cm & (cm - 1ULL)) != 0ULL) {
            ls82_d64_nsc_multi(a, nRow, aRow, oRow, cm, mte3Done);
        } else {
            const int32_t j = ls82_core::ls82_tz64(cm);
            const float val = ls82_d64_nsc_dot(a, nRow, aRow, j);
            if (!mte3Done) {
                m82_vu::wf<PIPE_MTE3, PIPE_S>(EVENT_ID1);
                mte3Done = true;
            }
            oRow[j] = val;
        }
    }
    if (!mte3Done) {
        m82_vu::wf<PIPE_MTE3, PIPE_S>(EVENT_ID1);
    }
    m82_vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID1);
    for (int32_t ti = 0; ti < a.trigCnt; ++ti) {
        const int32_t ld = a.trigLd[ti];
        m82_vu::st(1, 8, 0, 0, 0, a.ubNoMy + ld * 64, a.no + static_cast<int64_t>(a.nLo + ld) * 64);
    }
}

#endif

}  // namespace ls82_w64

#include "mesh_mp_d64_nmmfix.h"

#endif  // MESH_MP_D64_FUSED_H
