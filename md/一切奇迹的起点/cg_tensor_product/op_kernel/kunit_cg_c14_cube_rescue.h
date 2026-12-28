/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_CUBE_RESCUE_H
#define QIJI_KUNIT_CG_C14_CUBE_RESCUE_H

#include "kunit_cg_c14_cube_pipe.h"
#include "kunit_cg_rescue_batch_a.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void C14CubeAllocChannels(
    const int32_t* totO, int32_t width, int32_t naiv, int32_t* chO, int32_t& totCh) {
    totCh = 0;
    for (int32_t o = 0; o < width; ++o) {
        chO[o] = (totO[o] > 0) ? 1 : 0;
        totCh += chO[o];
    }
    while (totCh < naiv) {
        int32_t bestO = -1;
        int32_t bestLoad = 64;
        for (int32_t o = 0; o < width; ++o) {
            if (chO[o] <= 0) {
                continue;
            }
            const int32_t load = SafeCeilDiv32(totO[o], chO[o]);
            if (load > bestLoad) {
                bestLoad = load;
                bestO = o;
            }
        }
        if (bestO < 0) {
            break;
        }
        chO[bestO]++;
        totCh++;
    }
}

__aicore__ inline void C14CubeGlobalRescueO(
    const CgKernelArgs& args, const C14CubeLayout& lay, __ubuf__ const int32_t* up,
    __ubuf__ const int16_t* uAllCnt, int32_t o, int32_t nc, int32_t curCh, int32_t cBeg, int32_t cEnd) {
    __ubuf__ int32_t* uMyRows = reinterpret_cast<__ubuf__ int32_t*>(14592ULL);
    __ubuf__ uint16_t* uRawO = reinterpret_cast<__ubuf__ uint16_t*>(28672ULL);
    copy_gm_to_ubuf(uRawO, lay.gRows + static_cast<int64_t>(o) * lay.g.naiv * kCubeBinCap,
                    0, 1, static_cast<uint16_t>(lay.g.naiv * 2), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    int32_t wp = 0;
    for (int32_t ai = 0; ai < lay.g.naiv; ++ai) {
        const int32_t c = static_cast<int32_t>(uAllCnt[ai * 32 + o]);
        if (c == 0) {
            continue;
        }
        const int32_t aBase = static_cast<int32_t>((ai >> 1) * lay.per);
        __ubuf__ const uint16_t* srcR = uRawO + ai * kCubeBinCap;
        for (int32_t j = 0; j < c; ++j) {
            uMyRows[wp++] = aBase + static_cast<int32_t>(srcR[j]);
        }
    }
    const int32_t lc0 = (cBeg > curCh) ? (cBeg - curCh) : 0;
    const int32_t lc1 = (cEnd < curCh + nc) ? (cEnd - curCh) : nc;
    const int32_t st = SafeDiv32(lc0 * wp, nc);
    const int32_t en = SafeDiv32(lc1 * wp, nc);
    if (st < en) {
        RescueSingleOCube(args, up, uMyRows + st, en - st, o);
    }
}

__aicore__ inline int32_t C14CubeExchangeCounts(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    C14CubeBinState& st, __ubuf__ int16_t* uAllCnt, int32_t* totO) {
    __ubuf__ uint16_t* uLocBins = reinterpret_cast<__ubuf__ uint16_t*>(18688ULL);
    __ubuf__ int16_t* uLocCnt = reinterpret_cast<__ubuf__ int16_t*>(20480ULL);
    st.myCnt[31] = st.localOvf;
    for (int32_t o = 0; o < 32; ++o) {
        uLocCnt[o] = static_cast<int16_t>(st.myCnt[o]);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gCnt + lay.g.vid * 32, uLocCnt, 0, 1, 2, 0, 0);
    if (st.localOvf == 0) {
        copy_ubuf_to_gm(lay.gRows + lay.g.vid * kCubeBinCap, uLocBins,
                        0, static_cast<uint16_t>(args.width), 2, 0,
                        static_cast<uint16_t>((lay.g.naiv - 1) * 2));
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(9);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    copy_gm_to_ubuf(uAllCnt, lay.gCnt, 0, 1, static_cast<uint16_t>(lay.g.naiv * 2), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    int32_t globOvf = 0;
    for (int32_t o = 0; o < args.width; ++o) {
        totO[o] = 0;
    }
    for (int32_t ai = 0; ai < lay.g.naiv; ++ai) {
        __ubuf__ const int16_t* cp = uAllCnt + ai * 32;
        globOvf |= static_cast<int32_t>(cp[31]);
        for (int32_t o = 0; o < args.width; ++o) {
            totO[o] += static_cast<int32_t>(cp[o]);
        }
    }
    return globOvf;
}

__aicore__ inline bool C14CubeRunGlobalRescue(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, bool badPath, C14CubeBinState& st) {
    __ubuf__ int16_t* uAllCnt = reinterpret_cast<__ubuf__ int16_t*>(24576ULL);
    int32_t totO[32];
    const int32_t globOvf = C14CubeExchangeCounts(args, lay, st, uAllCnt, totO);
    bool didGlobal = false;
    if (globOvf == 0 && !badPath) {
        didGlobal = true;
        int32_t chO[32];
        int32_t totCh = 0;
        C14CubeAllocChannels(totO, args.width, lay.g.naiv, chO, totCh);
        int32_t cBeg = 0;
        int32_t cEnd = 0;
        C14ComputeChBounds(lay.g.vid, totCh, lay.g.naiv, cBeg, cEnd);
        int32_t curCh = 0;
        for (int32_t o = 0; o < args.width; ++o) {
            const int32_t nc = chO[o];
            if (nc > 0 && curCh + nc > cBeg && curCh < cEnd) {
                C14CubeGlobalRescueO(args, lay, up, uAllCnt, o, nc, curCh, cBeg, cEnd);
            }
            curCh += nc;
        }
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(10);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    return didGlobal;
}

__aicore__ inline uint8_t C14CubeOvLoadInputs(
    const CgKernelArgs& args, int64_t r0, int32_t m) {
    __ubuf__ float* uoutOv = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ float* uaOv = reinterpret_cast<__ubuf__ float*>(46080ULL);
    __ubuf__ float* ubOv = reinterpret_cast<__ubuf__ float*>(53248ULL);
    copy_gm_to_ubuf_align_b32(uoutOv, args.out + r0 * args.width,
                              0, 1, static_cast<uint32_t>(m * args.width * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(uaOv, const_cast<__gm__ float*>(args.a + r0 * 7),
                              0, 1, static_cast<uint32_t>(m * 28), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(ubOv, const_cast<__gm__ float*>(args.b + r0 * 7),
                              0, 1, static_cast<uint32_t>(m * 28), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint8_t ra = static_cast<uint8_t>((m * 7 + 63) >> 6);
    if ((m * 7 & 63) != 0) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        for (int32_t k = m * 7; k < static_cast<int32_t>(ra) * 64; ++k) {
            uaOv[k] = 0.0f;
            ubOv[k] = 0.0f;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }
    return ra;
}

__aicore__ inline void C14CubeOvLoadAndThresh(
    const CgKernelArgs& args, int64_t r0, int32_t m, uint8_t nw, float maxWl2Sq) {
    __ubuf__ float* uoutOv = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ float* uaOv = reinterpret_cast<__ubuf__ float*>(46080ULL);
    __ubuf__ float* ubOv = reinterpret_cast<__ubuf__ float*>(53248ULL);
    __ubuf__ float* usqaOv = reinterpret_cast<__ubuf__ float*>(60416ULL);
    __ubuf__ float* usqbOv = reinterpret_cast<__ubuf__ float*>(67584ULL);
    __ubuf__ uint64_t* ucmOv = reinterpret_cast<__ubuf__ uint64_t*>(74752ULL);
    const uint8_t ra = C14CubeOvLoadInputs(args, r0, m);
    SetNormMask(-1ULL, -1ULL);
    vmul(usqaOv, uaOv, uaOv, ra, 1, 1, 1, 8, 8, 8);
    vmul(usqbOv, ubOv, ubOv, ra, 1, 1, 1, 8, 8, 8);
    vmul(uoutOv, uoutOv, uoutOv, nw, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t s = 16; s >= 1; s >>= 1) {
        if (static_cast<int32_t>(ra) > s) {
            const int32_t rem = static_cast<int32_t>(ra) - s;
            const uint8_t cr = static_cast<uint8_t>((rem < s) ? rem : s);
            vmax(usqaOv, usqaOv, usqaOv + s * 64, cr, 1, 1, 1, 8, 8, 8);
            vmax(usqbOv, usqbOv, usqbOv + s * 64, cr, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    vcmax(usqaOv + 64, usqaOv, 1, 1, 1, 8, ONLY_VALUE);
    vcmax(usqbOv + 64, usqbOv, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float tth = (usqaOv[64] * usqbOv[64]) * 49.0f * maxWl2Sq;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(ucmOv), uoutOv, tth, nw, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
}

__aicore__ inline float C14CubeOvRowNormProd(__ubuf__ const float* uaOv, __ubuf__ const float* ubOv, int32_t lr) {
    __ubuf__ const float* ap = uaOv + lr * 7;
    __ubuf__ const float* bp = ubOv + lr * 7;
    float sa = 0.0f;
    float sb = 0.0f;
    for (int32_t k = 0; k < 7; ++k) {
        sa += ap[k] * ap[k];
        sb += bp[k] * bp[k];
    }
    return sa * sb;
}

__aicore__ inline void C14CubeOvScanWord(
    const CgKernelArgs& args, __ubuf__ const int32_t* up,
    int64_t r0, int32_t m, uint8_t nw, int32_t w, float maxWl2Sq,
    int32_t& clr, float& csab, int32_t* ovCnt) {
    constexpr int32_t kOvCap = 40;
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ int32_t* uMyRows = reinterpret_cast<__ubuf__ int32_t*>(14592ULL);
    __ubuf__ float* uoutOv = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ float* uaOv = reinterpret_cast<__ubuf__ float*>(46080ULL);
    __ubuf__ float* ubOv = reinterpret_cast<__ubuf__ float*>(53248ULL);
    __ubuf__ uint64_t* ucmOv = reinterpret_cast<__ubuf__ uint64_t*>(74752ULL);
    const int32_t ne = m * args.width;
    uint64_t bits = ucmOv[w];
    while (bits != 0ULL) {
        const int32_t bi = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = (w << 6) + bi;
        if (idx >= ne) {
            break;
        }
        const int32_t lr = C14IdxToLocalRow(idx, args.width);
        const int32_t o = idx - lr * args.width;
        if (lr != clr) {
            csab = C14CubeOvRowNormProd(uaOv, ubOv, lr);
            clr = lr;
        }
        if (uoutOv[idx] < csab * uWl2Sq[o]) {
            int32_t c = ovCnt[o];
            if (c == kOvCap) {
                RescueSingleOCube(args, up, uMyRows + o * kOvCap, c, o);
                ovCnt[o] = 0;
                c = 0;
                C14CubeOvLoadAndThresh(args, r0, m, nw, maxWl2Sq);
            }
            uMyRows[o * kOvCap + c] = static_cast<int32_t>(r0 + lr);
            ovCnt[o] = c + 1;
        }
    }
}

__aicore__ inline void C14CubeRunOverflowRescue(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, float maxWl2Sq) {
    const int64_t myT = lay.rEnd - lay.rStart;
    const int64_t hT = (myT + 1LL) >> 1;
    const int64_t sr0 = lay.rStart + static_cast<int64_t>(lay.g.sub) * hT;
    int64_t sr1 = sr0 + hT;
    if (sr1 > lay.rEnd) {
        sr1 = lay.rEnd;
    }
    __ubuf__ int32_t* uMyRows = reinterpret_cast<__ubuf__ int32_t*>(14592ULL);
    constexpr int32_t kOvCap = 40;
    int32_t ovCnt[32];
    for (int32_t o = 0; o < 32; ++o) {
        ovCnt[o] = 0;
    }
    for (int64_t r0 = sr0; r0 < sr1; r0 += 256LL) {
        const int32_t m = ((sr1 - r0) < 256LL) ? static_cast<int32_t>(sr1 - r0) : 256;
        const uint8_t nw = static_cast<uint8_t>((m * args.width + 63) >> 6);
        C14CubeOvLoadAndThresh(args, r0, m, nw, maxWl2Sq);
        int32_t clr = -1;
        float csab = 0.0f;
        for (int32_t w = 0; w < static_cast<int32_t>(nw); ++w) {
            C14CubeOvScanWord(args, up, r0, m, nw, w, maxWl2Sq, clr, csab, ovCnt);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    for (int32_t o = 0; o < args.width; ++o) {
        if (ovCnt[o] > 0) {
            RescueSingleOCube(args, up, uMyRows + o * kOvCap, ovCnt[o], o);
        }
    }
}

__aicore__ inline void C14CubeCollectGlobalTailBits(
    uint64_t bits, int32_t w, int64_t r, int32_t rows, int32_t width,
    __ubuf__ const float* uoutSc, __ubuf__ const float* usab0, __ubuf__ const float* uWl2Sq,
    int32_t* p3R, int8_t* p3O, int32_t& p3N) {
    while (bits != 0ULL) {
        const int32_t bi = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = (w << 6) + bi;
        const int32_t lr = idx >> 5;
        const int32_t o = idx & 31;
        if (lr < rows && o < width && uoutSc[idx] < usab0[lr] * uWl2Sq[o] && p3N < 64) {
            p3R[p3N] = static_cast<int32_t>(r + lr);
            p3O[p3N] = static_cast<int8_t>(o);
            ++p3N;
        }
    }
}

__aicore__ inline void C14CubeRunGlobalTail(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, float maxWl2Sq) {
    const int64_t gPer = SafeCeilDiv64(lay.globTail, static_cast<int64_t>(lay.g.naiv));
    const int64_t gr0 = lay.bnMain + lay.g.vid * gPer;
    int64_t gr1 = gr0 + gPer;
    if (gr1 > args.bn) {
        gr1 = args.bn;
    }
    if (gr0 >= gr1) {
        return;
    }
    const C14TailEvalBufs tb = MakeC14CubeTailBufs();
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uoRow = reinterpret_cast<__ubuf__ float*>(69888ULL);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(tb.uaRaw0 + 448, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(tb.ubRaw0 + 448, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(tb.ud8, zeroVal, 16, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    const int32_t outRowS = (args.width + 7) & ~7;
    int32_t p3R[64];
    int8_t p3O[64];
    int32_t p3N = 0;
    for (int64_t r = gr0; r < gr1; r += 64LL) {
        const int32_t rows = ((gr1 - r) < 64LL) ? static_cast<int32_t>(gr1 - r) : 64;
        const uint8_t nw2 = C14TailDotAndCmp(args, tb, r, rows, uoRow, outRowS, true, maxWl2Sq);
        for (int32_t w = 0; w < static_cast<int32_t>(nw2); ++w) {
            C14CubeCollectGlobalTailBits(
                tb.ucmpM[w], w, r, rows, args.width, tb.uoutSc, tb.usab0, uWl2Sq, p3R, p3O, p3N);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    for (int32_t k = 0; k < p3N; ++k) {
        RescueOneElemExact(args, up, static_cast<int64_t>(p3R[k]), static_cast<int32_t>(p3O[k]), 18688ULL);
    }
}

__aicore__ inline void RunC14CubeVec(const CgKernelArgs& args, const C14CubeLayout& lay) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ uint32_t* up8Off = reinterpret_cast<__ubuf__ uint32_t*>(12544ULL);
    __ubuf__ float* uaRaw0 = reinterpret_cast<__ubuf__ float*>(20736ULL);
    __ubuf__ float* uaRaw1 = reinterpret_cast<__ubuf__ float*>(22784ULL);
    __ubuf__ float* ubRaw0 = reinterpret_cast<__ubuf__ float*>(24832ULL);
    __ubuf__ float* ubRaw1 = reinterpret_cast<__ubuf__ float*>(26880ULL);
    __ubuf__ float* uInvWl2 = reinterpret_cast<__ubuf__ float*>(94464ULL);

    const bool badPath = C14VecInitPathAndPad(args, up, up8Off, uaRaw0, uaRaw1, ubRaw0, ubRaw1);
    const float alphaSq = 2.8e-4f * 2.8e-4f;
    if (lay.useGlobEx) {
        C14CubeBuildMGlobal(args, lay, up, badPath, alphaSq);
    } else {
        C14CubeBuildMLocal(args, lay, up, badPath, alphaSq);
    }
    float maxWl2Sq = 0.0f;
    float invW[32];
    C14BuildInvWl2Table(uWl2Sq, uInvWl2, args.width, maxWl2Sq, invW);
    C14CubeBinState st;
    for (int32_t o = 0; o < 32; ++o) {
        st.myCnt[o] = 0;
    }
    st.localOvf = 0;
    C14CubeRunMainPipe(args, lay, st);
    C14CubeRunTailPhases(args, lay, st);
    C14CubeRunVecTail(args, lay, maxWl2Sq, st);
    bool didGlobal = false;
    if (lay.useGlobEx) {
        didGlobal = C14CubeRunGlobalRescue(args, lay, up, badPath, st);
    }
    if (!didGlobal && !badPath) {
        C14CubeRunOverflowRescue(args, lay, up, maxWl2Sq);
    }
    if (lay.useGlobEx) {
        C14CubeRunGlobalTail(args, lay, up, maxWl2Sq);
    }
    if (badPath) {
        pipe_barrier(PIPE_ALL);
        C14FallbackGeneralAll(args, lay.g.vid, lay.g.naiv);
    }
    pipe_barrier(PIPE_ALL);
}

#endif

__aicore__ inline void RunCgC14Cube(const CgKernelArgs& args) {
    const C14CubeLayout lay = BuildC14CubeLayout(args);
#ifdef __DAV_C220_CUBE__
    RunC14CubeAic(args, lay);
#endif
#ifdef __DAV_C220_VEC__
    RunC14CubeVec(args, lay);
#endif
}

}

#endif
