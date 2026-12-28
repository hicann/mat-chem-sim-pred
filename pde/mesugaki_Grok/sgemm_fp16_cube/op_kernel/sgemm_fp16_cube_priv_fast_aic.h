/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "sgemm_fp16_cube_l0_ops.h"

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void PrivFastLoadAOrBToL1(
    __cbuf__ half* l1A, const __gm__ half* wsA, __cbuf__ half* l1B, const __gm__ half* wsB,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool ta, bool tb, bool bDirectNz)
{
    uint16_t aN = static_cast<uint16_t>(ta ? curTk : curTm);
    uint16_t aD = static_cast<uint16_t>(ta ? curTm : curTk);
    LoadGmToL1Nd2Nz(l1A, wsA, aN, aD, aD, aN);
    if (bDirectNz) {
        LoadGmToL1Direct(l1B, wsB, static_cast<uint16_t>(curTk));
    } else {
        uint16_t bN = static_cast<uint16_t>(tb ? curTn : curTk);
        uint16_t bD = static_cast<uint16_t>(tb ? curTk : curTn);
        LoadGmToL1Nd2Nz(l1B, wsB, bN, bD, bD, bN);
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiOneShot16(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool ta, bool tb)
{
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint32_t tkH0 = 128u;
    uint32_t tkH1 = curTk - 128u;
    LoadL1ToL0A(l0aHi[0], l1Ahi, curTm, tkH0, curTk, 0u, ta);
    LoadL1ToL0A(l0aLo[0], l1Alo, curTm, tkH0, curTk, 0u, ta);
    LoadL1ToL0B(l0bHi[0], l1Bhi, tkH0, curTn, curTk, curTn, 0u, 0u, tb);
    LoadL1ToL0B(l0bLo[0], l1Blo, tkH0, curTn, curTk, curTn, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID2);
    CubeDekker3Mad(
        l0c, l0aHi[0], l0aLo[0], l0bHi[0], l0bLo[0],
        static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH0), static_cast<uint16_t>(curTn),
        true, (curTm * curTn < 4096u));
    LoadL1ToL0A(l0aHi[1], l1Ahi, curTm, tkH1, curTk, 8u, ta);
    LoadL1ToL0A(l0aLo[1], l1Alo, curTm, tkH1, curTk, 8u, ta);
    LoadL1ToL0B(l0bHi[1], l1Bhi, tkH1, curTn, curTk, curTn, 8u, 0u, tb);
    LoadL1ToL0B(l0bLo[1], l1Blo, tkH1, curTn, curTk, curTn, 8u, 0u, tb);
    SyncMte1ToM(EVENT_ID3);
    CubeDekker3Mad(
        l0c, l0aHi[1], l0aLo[1], l0bHi[1], l0bLo[1],
        static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH1), static_cast<uint16_t>(curTn),
        false, (curTm * curTn < 4096u) || (tkH1 < 64u));
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiRetain1(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    const __gm__ half* wsAlo, const __gm__ half* wsBlo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool ta, bool tb, bool bDirectNz)
{
    __ca__ half* rAhi = reinterpret_cast<__ca__ half*>(0x0000u);
    __ca__ half* rAlo = reinterpret_cast<__ca__ half*>(0x8000u);
    __cb__ half* rBhi = reinterpret_cast<__cb__ half*>(0x0000u);
    __cb__ half* rBlo = reinterpret_cast<__cb__ half*>(0x8000u);
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    bool needBar = (curTm * curTn < 4096u) || (curTk < 64u);
    LoadL1ToL0A(rAhi, l1Ahi, curTm, curTk, curTk, 0u, ta);
    LoadL1ToL0B(rBhi, l1Bhi, curTk, curTn, curTk, curTn, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID2);
    mad(l0c, rAhi, rBhi, static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTn), 0, false, false, true);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
    AscendC::CrossCoreWaitFlag<2>(1u);
    PrivFastLoadAOrBToL1(l1Alo, wsAlo, l1Blo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL1ToL0A(rAlo, l1Alo, curTm, curTk, curTk, 0u, ta);
    LoadL1ToL0B(rBlo, l1Blo, curTk, curTn, curTk, curTn, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID3);
    CubeDekker2CrossMad(
        l0c, rAhi, rAlo, rBhi, rBlo,
        static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTn),
        false, needBar, needBar);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiRetain2(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    const __gm__ half* wsAlo, const __gm__ half* wsBlo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool ta, bool tb, bool bDirectNz)
{
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint32_t tkH0 = 128u, tkH1 = curTk - 128u;
    bool nb0 = (curTm * curTn < 4096u);
    bool nb1 = (curTm * curTn < 4096u) || (tkH1 < 64u);
    LoadL1ToL0A(l0aHi[0], l1Ahi, curTm, tkH0, curTk, 0u, ta);
    LoadL1ToL0B(l0bHi[0], l1Bhi, tkH0, curTn, curTk, curTn, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID2);
    mad(l0c, l0aHi[0], l0bHi[0], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH0), static_cast<uint16_t>(curTn), 0, false, false, true);
    if (nb0) { pipe_barrier(PIPE_M); }
    LoadL1ToL0A(l0aHi[1], l1Ahi, curTm, tkH1, curTk, 8u, ta);
    LoadL1ToL0B(l0bHi[1], l1Bhi, tkH1, curTn, curTk, curTn, 8u, 0u, tb);
    SyncMte1ToM(EVENT_ID3);
    mad(l0c, l0aHi[1], l0bHi[1], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH1), static_cast<uint16_t>(curTn), 0, false, false, false);
    if (nb1) { pipe_barrier(PIPE_M); }
    AscendC::CrossCoreWaitFlag<2>(1u);
    PrivFastLoadAOrBToL1(l1Alo, wsAlo, l1Blo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL1ToL0A(l0aLo[0], l1Alo, curTm, tkH0, curTk, 0u, ta);
    LoadL1ToL0B(l0bLo[0], l1Blo, tkH0, curTn, curTk, curTn, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID2);
    CubeDekker2CrossMad(l0c, l0aHi[0], l0aLo[0], l0bHi[0], l0bLo[0], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH0), static_cast<uint16_t>(curTn), false, nb0, nb0);
    LoadL1ToL0A(l0aLo[1], l1Alo, curTm, tkH1, curTk, 8u, ta);
    LoadL1ToL0B(l0bLo[1], l1Blo, tkH1, curTn, curTk, curTn, 8u, 0u, tb);
    SyncMte1ToM(EVENT_ID3);
    CubeDekker2CrossMad(l0c, l0aHi[1], l0aLo[1], l0bHi[1], l0bLo[1], static_cast<uint16_t>(curTm), static_cast<uint16_t>(tkH1), static_cast<uint16_t>(curTn), false, nb1, nb1);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiGeneralPass(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, uint32_t numSub,
    bool ta, bool tb, bool crossPass, bool& l0Busy0, bool& l0Busy1)
{
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    for (uint32_t kSub = 0u; kSub < numSub; ++kSub) {
        uint32_t kOff = kSub * 64u;
        uint32_t curTkSub = (curTk - kOff < 64u) ? (curTk - kOff) : 64u;
        uint32_t s = kSub & 1u;
        event_t evS = s ? EVENT_ID3 : EVENT_ID2;
        if (s == 0u && l0Busy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); l0Busy0 = false; }
        if (s == 1u && l0Busy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); l0Busy1 = false; }
        LoadL1ToL0A(l0aHi[s], l1Ahi, curTm, curTkSub, curTk, kOff >> 4, ta);
        LoadL1ToL0B(l0bHi[s], l1Bhi, curTkSub, curTn, curTk, curTn, kOff >> 4, 0u, tb);
        if (crossPass) {
            LoadL1ToL0A(l0aLo[s], l1Alo, curTm, curTkSub, curTk, kOff >> 4, ta);
            LoadL1ToL0B(l0bLo[s], l1Blo, curTkSub, curTn, curTk, curTn, kOff >> 4, 0u, tb);
        }
        SyncMte1ToM(evS);
        bool needBar = (curTm * curTn < 4096u) || (curTkSub < 64u);
        if (!crossPass) {
            mad(l0c, l0aHi[s], l0bHi[s], static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(curTn), 0, false, false, (kSub == 0u));
            if (needBar) { pipe_barrier(PIPE_M); }
        } else {
            CubeDekker2CrossMad(l0c, l0aHi[s], l0aLo[s], l0bHi[s], l0bLo[s], static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(curTn), false, needBar, needBar);
        }
        set_flag(PIPE_M, PIPE_MTE1, evS);
        if (s == 0u) { l0Busy0 = true; } else { l0Busy1 = true; }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiGeneral(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    const __gm__ half* wsAlo, const __gm__ half* wsBlo,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, bool ta, bool tb, bool bDirectNz)
{
    bool l0Busy0 = false, l0Busy1 = false;
    uint32_t numSub = (curTk + 63u) >> 6;
    PrivFastEarlyHiGeneralPass(l1Ahi, l1Alo, l1Bhi, l1Blo, curTm, curTn, curTk, numSub, ta, tb, false, l0Busy0, l0Busy1);
    AscendC::CrossCoreWaitFlag<2>(1u);
    PrivFastLoadAOrBToL1(l1Alo, wsAlo, l1Blo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    SyncMte2ToMte1(EVENT_ID1);
    PrivFastEarlyHiGeneralPass(l1Ahi, l1Alo, l1Bhi, l1Blo, curTm, curTn, curTk, numSub, ta, tb, true, l0Busy0, l0Busy1);
    if (l0Busy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (l0Busy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiAic(
    __gm__ float* cDst, __gm__ uint8_t* myWs, uint32_t mr, uint32_t nr, uint32_t N,
    uint32_t curTm, uint32_t curTn, uint32_t kpLen, uint32_t splitK, uint32_t blkNum,
    bool ta, bool tb, bool needScaleC, bool oneShot16)
{
    uint32_t curTk = Align16(kpLen);
    uint64_t aPl = Align512(static_cast<uint64_t>(curTm) * curTk * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(curTk) * curTn * 2ULL);
    const __gm__ half* wsAhi = reinterpret_cast<const __gm__ half*>(myWs);
    const __gm__ half* wsAlo = reinterpret_cast<const __gm__ half*>(myWs + aPl);
    const __gm__ half* wsBhi = reinterpret_cast<const __gm__ half*>(myWs + 2ULL * aPl);
    const __gm__ half* wsBlo = reinterpret_cast<const __gm__ half*>(myWs + 2ULL * aPl + bPl);
    __cbuf__ half* l1Ahi = reinterpret_cast<__cbuf__ half*>(0x00000u);
    __cbuf__ half* l1Alo = reinterpret_cast<__cbuf__ half*>(0x10000u);
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x20000u);
    __cbuf__ half* l1Blo = reinterpret_cast<__cbuf__ half*>(0x30000u);
    bool bDirectNz = (!tb && curTn == 16u);
    bool l0Retain1 = (curTk <= 128u) && (curTm * curTk <= 16384u) && (curTk * curTn <= 16384u);
    bool l0Retain2 = (curTk > 128u) && (curTk <= 256u) && (curTm <= 64u) && (curTn <= 64u);
    AscendC::CrossCoreWaitFlag<2>(0u);
    PrivFastLoadAOrBToL1(l1Ahi, wsAhi, l1Bhi, wsBhi, curTm, curTn, curTk, ta, tb, bDirectNz);
    if (oneShot16 && l0Retain2) { PrivFastLoadAOrBToL1(l1Alo, wsAlo, l1Blo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz); }
    SyncMte2ToMte1(EVENT_ID0);
    if (oneShot16 && l0Retain2) {
        PrivFastEarlyHiOneShot16(l1Ahi, l1Alo, l1Bhi, l1Blo, curTm, curTn, curTk, ta, tb);
    } else if (l0Retain1) {
        PrivFastEarlyHiRetain1(l1Ahi, l1Alo, l1Bhi, l1Blo, wsAlo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    } else if (l0Retain2) {
        PrivFastEarlyHiRetain2(l1Ahi, l1Alo, l1Bhi, l1Blo, wsAlo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    } else {
        PrivFastEarlyHiGeneral(l1Ahi, l1Alo, l1Bhi, l1Blo, wsAlo, wsBlo, curTm, curTn, curTk, ta, tb, bDirectNz);
    }
    CubeFlushL0cToGm(cDst, reinterpret_cast<__cc__ float*>(0x00000u), mr, nr, N, curTm, EVENT_ID6);
    if (splitK > 1u && blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(3u); AscendC::CrossCoreWaitFlag<0>(3u); }
    if (splitK > 1u || needScaleC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamSubLoop(
    __cbuf__ half* l1AhiS, __cbuf__ half* l1AloS, __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS,
    uint32_t curTm, uint32_t curTn, uint32_t curTk, uint32_t s, event_t evL1,
    bool ta, bool tb, uint32_t& kSubGlob, bool& l1Busy0, bool& l1Busy1, bool& l0Busy0, bool& l0Busy1)
{
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint32_t numSub = (curTk + 63u) >> 6;
    for (uint32_t kSub = 0u; kSub < numSub; ++kSub, ++kSubGlob) {
        uint32_t kOff = kSub * 64u;
        uint32_t curTkSub = (curTk - kOff < 64u) ? (curTk - kOff) : 64u;
        uint32_t ls = kSubGlob & 1u;
        event_t evL0 = ls ? EVENT_ID3 : EVENT_ID2;
        if (ls == 0u && l0Busy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); l0Busy0 = false; }
        if (ls == 1u && l0Busy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); l0Busy1 = false; }
        LoadL1ToL0A(l0aHi[ls], l1AhiS, curTm, curTkSub, curTk, kOff >> 4, ta);
        LoadL1ToL0A(l0aLo[ls], l1AloS, curTm, curTkSub, curTk, kOff >> 4, ta);
        LoadL1ToL0B(l0bHi[ls], l1BhiS, curTkSub, curTn, curTk, curTn, kOff >> 4, 0u, tb);
        LoadL1ToL0B(l0bLo[ls], l1BloS, curTkSub, curTn, curTk, curTn, kOff >> 4, 0u, tb);
        if (kSub + 1u == numSub) {
            set_flag(PIPE_MTE1, PIPE_MTE2, evL1);
            if (s == 0u) { l1Busy0 = true; } else { l1Busy1 = true; }
        }
        SyncMte1ToM(evL0);
        CubeDekker3Mad(
            l0c, l0aHi[ls], l0aLo[ls], l0bHi[ls], l0bLo[ls],
            static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(curTn),
            (kSubGlob == 0u), (curTm * curTn < 4096u) || (curTkSub < 64u));
        set_flag(PIPE_M, PIPE_MTE1, evL0);
        if (ls == 0u) { l0Busy0 = true; } else { l0Busy1 = true; }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamAic(
    __gm__ float* cDst, __gm__ uint8_t* myWs, uint32_t mr, uint32_t nr, uint32_t N, uint32_t K,
    uint32_t curTm, uint32_t curTn, uint32_t tk, bool ta, bool tb, bool needScaleC)
{
    uint32_t numK = (K + tk - 1u) / tk;
    uint64_t aPl = Align512(static_cast<uint64_t>(curTm) * tk * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(tk) * curTn * 2ULL);
    uint64_t slotBytes = 2ULL * (aPl + bPl);
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x10000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x04000u), reinterpret_cast<__cbuf__ half*>(0x14000u)};
    __cbuf__ half* l1Bhi[2] = {reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__cbuf__ half*>(0x18000u)};
    __cbuf__ half* l1Blo[2] = {reinterpret_cast<__cbuf__ half*>(0x0C000u), reinterpret_cast<__cbuf__ half*>(0x1C000u)};
    bool bDirectNz = (!tb && curTn == 16u);
    bool l1Busy0 = false, l1Busy1 = false, l0Busy0 = false, l0Busy1 = false;
    uint32_t kSubGlob = 0u;
    for (uint32_t kIdx = 0u; kIdx < numK; ++kIdx) {
        uint32_t kk = kIdx * tk;
        uint32_t curTk = Align16((K - kk < tk) ? (K - kk) : tk);
        uint32_t s = kIdx & 1u;
        event_t evL1 = s ? EVENT_ID1 : EVENT_ID0;
        __gm__ uint8_t* slot = myWs + static_cast<uint64_t>(s) * slotBytes;
        if (s == 0u && l1Busy0) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); l1Busy0 = false; }
        if (s == 1u && l1Busy1) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1); l1Busy1 = false; }
        AscendC::CrossCoreWaitFlag<2>(s);
        PrivFastLoadAOrBToL1(l1Ahi[s], reinterpret_cast<const __gm__ half*>(slot), l1Bhi[s], reinterpret_cast<const __gm__ half*>(slot + 2ULL * aPl), curTm, curTn, curTk, ta, tb, bDirectNz);
        PrivFastLoadAOrBToL1(l1Alo[s], reinterpret_cast<const __gm__ half*>(slot + aPl), l1Blo[s], reinterpret_cast<const __gm__ half*>(slot + 2ULL * aPl + bPl), curTm, curTn, curTk, ta, tb, bDirectNz);
        if (kIdx + 2u < numK) { AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(2u + s); }
        SyncMte2ToMte1(evL1);
        PrivFastStreamSubLoop(l1Ahi[s], l1Alo[s], l1Bhi[s], l1Blo[s], curTm, curTn, curTk, s, evL1, ta, tb, kSubGlob, l1Busy0, l1Busy1, l0Busy0, l0Busy1);
    }
    if (l1Busy0) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); }
    if (l1Busy1) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1); }
    if (l0Busy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (l0Busy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    CubeFlushL0cToGm(cDst, reinterpret_cast<__cc__ float*>(0x00000u), mr, nr, N, curTm, EVENT_ID6);
    if (needScaleC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

template <bool STREAM = false, bool TA = false, bool TB = false, bool SCALED = false>
__aicore__ __attribute__((always_inline)) inline void RunPrivFastAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t splitK = STREAM ? 1u : t.splitK;
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num());
    bool ta = STREAM ? TA : ((t.flags & 1u) != 0u);
    bool tb = STREAM ? TB : ((t.flags & 2u) != 0u);
    bool needScaleC = SCALED || ((t.flags & 16u) != 0u);
    uint32_t tpb = t.mStrips * t.nStrips;
    uint64_t cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    __gm__ float* partBase = reinterpret_cast<__gm__ float*>(wsBase + static_cast<uint64_t>(blkNum) * t.wsClusterBytes);
    uint64_t partStrideElems = Align128(static_cast<uint64_t>(t.batch) * cBatchElems);
    set_nd_para(1ULL);
    set_atomic_none();
    pipe_barrier(PIPE_FIX);
    if (cid >= t.batch * tpb * splitK) {
        if (splitK > 1u && blkNum > 1u) {
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(3u);
            AscendC::CrossCoreWaitFlag<0>(3u);
        }
        if (splitK > 1u) {
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u);
        }
        return;
    }
    uint32_t kPart = cid % splitK, tile = cid / splitK, b = tile / tpb, rem = tile - b * tpb;
    uint32_t m0 = 0u, mr = 0u, n0 = 0u, nr = 0u, kp0 = 0u, kpLen = t.K;
    CalcStrip16(t.M, t.mStrips, rem / t.nStrips, m0, mr);
    CalcStrip16(t.N, t.nStrips, rem % t.nStrips, n0, nr);
    if (splitK > 1u) {
        CalcStrip128(t.K, splitK, kPart, kp0, kpLen);
    }
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __gm__ float* cOutBase = (splitK > 1u) ? (partBase + static_cast<uint64_t>(kPart) * partStrideElems) : cGm;
    __gm__ float* cDst = cOutBase + b * cBatchElems + static_cast<uint64_t>(m0) * t.N + n0;
    if (!STREAM && ((t.flags & 8192u) != 0u)) {
        PrivFastEarlyHiAic(
            cDst, myWs, mr, nr, t.N, Align16(mr), Align16(nr), kpLen, splitK, blkNum,
            ta, tb, needScaleC, (t.flags & 131072u) != 0u);
        return;
    }
    PrivFastStreamAic(cDst, myWs, mr, nr, t.N, t.K, Align16(mr), Align16(nr), STREAM ? 256u : t.tk, ta, tb, needScaleC);
}

}  // namespace sgemm_v10
