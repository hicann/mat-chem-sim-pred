/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_CUBE_OPS_H
#define MESH_MP_CUBE_OPS_H

#include "mesh_mp_vu_base.h"

namespace ls82_mm {

#ifdef __DAV_C220_CUBE__

static __aicore__ inline void ls82_c_init() {
    AscendC::SetHF32Mode(false);
    set_padding(0);
    set_atomic_none();
    set_nd_para(0x1ULL);
}

static __aicore__ inline void ls82_c_nd2nz(
    __cbuf__ float* l1Dst, __gm__ const float* gmSrc, int32_t rows, int32_t cols) {
    const int32_t full16 = rows >> 4;
    const int32_t rem = rows & 15;
    const uint16_t uCols = static_cast<uint16_t>(cols);
    const uint16_t tileElems = static_cast<uint16_t>(cols << 4);
    if (rem != 0) {
        const int32_t baseRow = full16 << 4;
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1Dst + baseRow * cols,
            const_cast<__gm__ float*>(gmSrc + static_cast<int64_t>(baseRow) * cols),
            0, 1, static_cast<uint16_t>(rem), uCols, 0, uCols, 16, 1, 0);
    }
    if (full16 != 0) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1Dst, const_cast<__gm__ float*>(gmSrc),
            0, static_cast<uint16_t>(full16), 16, uCols, tileElems, uCols, 16, 1, tileElems);
    }
}

static __aicore__ inline void ls82_c_syncl1() {
    m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
}

static __aicore__ inline void ls82_c_w2l0b(__cb__ float* l0b, __cbuf__ float* l1b, int32_t K, int32_t N) {
    const int32_t kBlk = K >> 4;
    const int32_t nBlk = N >> 4;
    for (int32_t nf = 0; nf < nBlk; ++nf) {
        load_cbuf_to_cb_transpose(
            l0b + nf * 128, l1b + nf * 256,
            0, static_cast<uint8_t>(kBlk), static_cast<uint16_t>(nBlk),
            static_cast<uint16_t>(2 * nBlk - 1), inc, static_cast<uint16_t>(nBlk - 1));
    }
}

static __aicore__ inline void ls82_c_ldta(
    __cbuf__ float* l1Dst, __gm__ const float* gmA,
    int64_t mBeg, int64_t myM, int32_t tileM, int32_t K, int32_t ti) {
    const int64_t mo = static_cast<int64_t>(ti) * tileM;
    const int32_t curM = static_cast<int32_t>((myM - mo < tileM) ? (myM - mo) : tileM);
    ls82_c_nd2nz(l1Dst, gmA + (mBeg + mo) * K, curM, K);
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_mm64_prefetch(
    __gm__ const float* gmA, int64_t myM, __cbuf__ float* sBufNxt, event_t evNxt, int32_t t, int32_t nTiles) {
    if (t + 1 < nTiles) {
        if (t >= 1) {
            m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(evNxt);
        }
        ls82_c_ldta(sBufNxt, gmA, 0, myM, 128, 64, t + 1);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(evNxt);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_mm64_tile(
    __gm__ const float* gmA, __cb__ float* cMatB, __gm__ float* gmC, int64_t myM,
    __cbuf__ float* const* sBufA, __ca__ float* const* cMatA, __cc__ float* const* cAcc,
    const event_t* ev, int32_t t, int32_t nTiles) {
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    const int64_t mo = static_cast<int64_t>(t) << 7;
    const int32_t curM = static_cast<int32_t>((myM - mo < 128) ? (myM - mo) : 128);
    const int32_t m16 = (curM + 15) & ~15;
    const uint16_t madM = static_cast<uint16_t>((curM == 1) ? 2 : curM);
    ls82_c_mm64_prefetch(gmA, myM, sBufA[ns], ev[ns], t, nTiles);
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[cs]);
    if (t >= 2) {
        m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    m82_vu::lca<false, inc>(static_cast<uint8_t>((m16 >> 4) * 8), 1, 0, 0, 0, sBufA[cs], cMatA[cs]);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[cs]);
    }
    m82_vu::sy<PIPE_MTE1, PIPE_M>(ev[cs]);
    if (t >= 2) {
        m82_vu::wf<PIPE_FIX, PIPE_M>(ev[cs]);
    }
    m82_vu::mm<true, false, true>(madM, 64, 64, 3, cMatA[cs], cMatB, cAcc[cs]);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    copy_matrix_cc_to_gm(gmC + mo * 64, cAcc[cs], 0, 64, static_cast<uint16_t>(curM),
                         64, static_cast<uint16_t>(m16), 3, QuantMode_t::NoQuant, 0, false, true);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(ev[cs]);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_mm64(
    __gm__ const float* gmA, __cb__ float* cMatB, __gm__ float* gmC, int64_t myM) {
    if (myM <= 0) {
        return;
    }
    __cbuf__ float* sBufA[2] = {
        reinterpret_cast<__cbuf__ float*>(81920), reinterpret_cast<__cbuf__ float*>(114688)
    };
    __ca__ float* cMatA[2] = {
        reinterpret_cast<__ca__ float*>(0), reinterpret_cast<__ca__ float*>(32768)
    };
    __cc__ float* cAcc[2] = {
        reinterpret_cast<__cc__ float*>(0), reinterpret_cast<__cc__ float*>(32768)
    };
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t nTiles = static_cast<int32_t>((myM + 127) >> 7);

    ls82_c_ldta(sBufA[0], gmA, 0, myM, 128, 64, 0);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    for (int32_t t = 0; t < nTiles; ++t) {
        ls82_c_mm64_tile(gmA, cMatB, gmC, myM, sBufA, cMatA, cAcc, ev, t, nTiles);
    }
    m82_vu::sy<PIPE_MTE1, PIPE_MTE2>(EVENT_ID2);
    m82_vu::sy<PIPE_M, PIPE_MTE1>(EVENT_ID2);
    m82_vu::sy<PIPE_FIX, PIPE_M>(EVENT_ID2);
}

static __aicore__ inline void ls82_c_mm32_tile(
    __gm__ const float* gmA, __cb__ float* cMatB, __gm__ float* gmC, int64_t myM,
    __cbuf__ float* const* sBufA, __ca__ float* const* cMatA, __cc__ float* const* cAcc,
    const event_t* ev, int32_t t, int32_t nTiles) {
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    const int64_t mo = static_cast<int64_t>(t) << 8;
    const int32_t ma = static_cast<int32_t>((myM - mo < 256) ? (myM - mo) : 256);
    const int32_t mr = (ma + 15) & ~15;
    if (t + 1 < nTiles) {
        m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(ev[ns]);
        ls82_c_ldta(sBufA[ns], gmA, 0, myM, 256, 32, t + 1);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(ev[ns]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[cs]);
    m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[cs]);
    m82_vu::lca<false, inc>(static_cast<uint8_t>((mr >> 4) * 4), 1, 0, 0, 0, sBufA[cs], cMatA[cs]);
    m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[cs]);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(ev[cs]);
    m82_vu::wf<PIPE_FIX, PIPE_M>(ev[cs]);
    m82_vu::mm<true, false, true>(
        static_cast<uint16_t>((ma == 1) ? 2 : ma), 32, 32, 0, cMatA[cs], cMatB, cAcc[cs]);
    m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    m82_vu::sy<PIPE_M, PIPE_FIX>(ev[cs]);
    copy_matrix_cc_to_gm(gmC + mo * 32, cAcc[cs], 0, 32, static_cast<uint16_t>(ma),
                         32, static_cast<uint16_t>(mr), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::sf<PIPE_FIX, PIPE_M>(ev[cs]);
}

static __aicore__ inline void ls82_c_mm32(
    __gm__ const float* gmA, __cb__ float* cMatB, __gm__ float* gmC, int64_t myM) {
    if (myM <= 0) {
        return;
    }
    __cbuf__ float* sBufA[2] = {
        reinterpret_cast<__cbuf__ float*>(4096), reinterpret_cast<__cbuf__ float*>(36864)
    };
    __ca__ float* cMatA[2] = {
        reinterpret_cast<__ca__ float*>(0), reinterpret_cast<__ca__ float*>(32768)
    };
    __cc__ float* cAcc[2] = {
        reinterpret_cast<__cc__ float*>(0), reinterpret_cast<__cc__ float*>(32768)
    };
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t nTiles = static_cast<int32_t>((myM + 255) >> 8);
    m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
    m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID1);
    m82_vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    m82_vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID1);
    m82_vu::sf<PIPE_FIX, PIPE_M>(EVENT_ID0);
    m82_vu::sf<PIPE_FIX, PIPE_M>(EVENT_ID1);
    m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
    ls82_c_ldta(sBufA[0], gmA, 0, myM, 256, 32, 0);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    for (int32_t t = 0; t < nTiles; ++t) {
        ls82_c_mm32_tile(gmA, cMatB, gmC, myM, sBufA, cMatA, cAcc, ev, t, nTiles);
    }
    m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID1);
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1);
    m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID0);
    m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_mm64_l1b_tile(
    __gm__ const float* gmA, __cb__ float* cMatB, __gm__ float* gmC, int64_t myM,
    __cbuf__ float* const* sBufA, __ca__ float* const* cMatA, __cc__ float* const* cAcc,
    const event_t* ev, int32_t t, int32_t nTiles) {
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    const int64_t mo = static_cast<int64_t>(t) << 7;
    const int32_t curM = static_cast<int32_t>((myM - mo < 128) ? (myM - mo) : 128);
    const int32_t m16 = (curM + 15) & ~15;
    ls82_c_mm64_prefetch(gmA, myM, sBufA[ns], ev[ns], t, nTiles);
    m82_vu::wf<PIPE_MTE1, PIPE_M>(ev[cs]);
    if (t >= 2) {
        m82_vu::wf<PIPE_FIX, PIPE_M>(ev[cs]);
    }
    m82_vu::mm<true, false, true>(
        static_cast<uint16_t>((curM == 1) ? 2 : curM), 64, 64, 0, cMatA[cs], cMatB, cAcc[cs]);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    m82_vu::sf<PIPE_M, PIPE_FIX>(ev[cs]);
    if (t + 1 < nTiles) {
        const int64_t nmo = mo + 128;
        const int32_t nm = static_cast<int32_t>((myM - nmo < 128) ? (myM - nmo) : 128);
        const int32_t nm16 = (nm + 15) & ~15;
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[ns]);
        if (t >= 1) {
            m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[ns]);
        }
        m82_vu::lca<false, inc>(static_cast<uint8_t>((nm16 >> 4) * 8), 1, 0, 0, 0, sBufA[ns], cMatA[ns]);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(ev[ns]);
        if (t + 3 < nTiles) {
            m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[ns]);
        }
    }
    m82_vu::wf<PIPE_M, PIPE_FIX>(ev[cs]);
    copy_matrix_cc_to_gm(gmC + mo * 64, cAcc[cs], 0, 64, static_cast<uint16_t>(curM),
                         64, static_cast<uint16_t>(m16), 0, QuantMode_t::NoQuant, 0, false, true);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(ev[cs]);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_mm64_l1b(
    __gm__ const float* gmA, __cbuf__ float* sBufB, __gm__ float* gmC, int64_t myM) {
    if (myM <= 0) {
        m82_vu::pb<PIPE_ALL>();
        return;
    }
    __cbuf__ float* sBufA[2] = {
        reinterpret_cast<__cbuf__ float*>(81920), reinterpret_cast<__cbuf__ float*>(114688)
    };
    __ca__ float* cMatA[2] = {
        reinterpret_cast<__ca__ float*>(0), reinterpret_cast<__ca__ float*>(32768)
    };
    __cb__ float* cMatB = reinterpret_cast<__cb__ float*>(0);
    __cc__ float* cAcc[2] = {
        reinterpret_cast<__cc__ float*>(0), reinterpret_cast<__cc__ float*>(32768)
    };
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };

    ls82_c_w2l0b(cMatB, sBufB, 64, 64);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);

    const int32_t nTiles = static_cast<int32_t>((myM + 127) >> 7);
    ls82_c_ldta(sBufA[0], gmA, 0, myM, 128, 64, 0);
    m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    const int32_t m0 = static_cast<int32_t>((myM < 128) ? myM : 128);
    const int32_t m016 = (m0 + 15) & ~15;
    m82_vu::lca<false, inc>(static_cast<uint8_t>((m016 >> 4) * 8), 1, 0, 0, 0, sBufA[0], cMatA[0]);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    if (nTiles > 2) {
        m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
    }
    for (int32_t t = 0; t < nTiles; ++t) {
        ls82_c_mm64_l1b_tile(gmA, cMatB, gmC, myM, sBufA, cMatA, cAcc, ev, t, nTiles);
    }
    m82_vu::pb<PIPE_ALL>();
}

#endif

}  // namespace ls82_mm

#include "mesh_mp_cube_k1.h"

#endif  // MESH_MP_CUBE_OPS_H
