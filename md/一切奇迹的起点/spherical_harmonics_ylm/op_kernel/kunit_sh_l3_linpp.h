/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_L3_LINPP_H
#define QIJI_SH_L3_LINPP_H

#include "kunit_sh_vec_poly.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

template <int SOA_S>
__aicore__ inline void ShL3InitDeintVaTables(
    __ubuf__ uint64_t* vaT, uint16_t soaBlk, uint16_t in0Blk) {
    constexpr uint16_t CH_BLK = static_cast<uint16_t>((SOA_S * 4) >> 5);
    uint16_t dBase[3] = {
        static_cast<uint16_t>(soaBlk + 4 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 5 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 6 * CH_BLK)
    };
    int ch = 0;
    uint16_t blkOff = 0;
    for (int k = 0; k < 3; ++k) {
        uint16_t dd[16];
        uint16_t s0[16];
        for (int pair = 0; pair < 8; ++pair) {
            int i0 = pair * 2;
            s0[i0] = static_cast<uint16_t>(in0Blk + i0 * 3 + k);
            s0[i0 + 1] = static_cast<uint16_t>(in0Blk + (i0 + 1) * 3 + k);
            uint16_t db = static_cast<uint16_t>(dBase[ch] + blkOff);
            dd[i0] = db;
            dd[i0 + 1] = static_cast<uint16_t>(db + 1);
            if (++ch == 3) {
                ch = 0;
                blkOff += 2;
            }
        }
        ShStoreVa16(vaT + k * 4, dd);
        ShStoreVa16(vaT + (3 + k) * 4, s0);
    }
}

template <int SOA_S>
__aicore__ inline void ShL3InitLinVaTables(__ubuf__ uint64_t* vaT, uint16_t soaBlk) {
    constexpr uint16_t CH_BLK = static_cast<uint16_t>((SOA_S * 4) >> 5);
    uint16_t dBase[3] = {
        static_cast<uint16_t>(soaBlk + 4 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 5 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 6 * CH_BLK)
    };
    uint16_t linDstB[3] = {
        static_cast<uint16_t>(soaBlk + 3 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 1 * CH_BLK),
        static_cast<uint16_t>(soaBlk + 2 * CH_BLK)
    };
    for (int c = 0; c < 3; ++c) {
        uint16_t dd[16];
        uint16_t ss[16];
        for (int r = 0; r < 8; ++r) {
            ss[r] = static_cast<uint16_t>(dBase[c] + 2 * r);
            ss[r + 8] = static_cast<uint16_t>(dBase[c] + 2 * r + 1);
            dd[2 * r] = static_cast<uint16_t>(linDstB[c] + r);
            dd[2 * r + 1] = static_cast<uint16_t>(linDstB[c] + r + 8);
        }
        ShStoreVa16(vaT + (9 + c) * 4, dd);
        ShStoreVa16(vaT + (12 + c) * 4, ss);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

template <int SOA_S>
__aicore__ inline void ShL3InitPackAndIn1Va(
    __ubuf__ uint64_t* vaT, uint16_t soaBlk, uint16_t in1Blk, uint16_t o0Blk, uint16_t o1Blk) {
    constexpr uint16_t CH_BLK = static_cast<uint16_t>((SOA_S * 4) >> 5);
    for (int k = 0; k < 3; ++k) {
        uint16_t s1[16];
        for (int i = 0; i < 16; ++i) {
            s1[i] = static_cast<uint16_t>(in1Blk + i * 3 + k);
        }
        ShStoreVa16(vaT + (6 + k) * 4, s1);
    }
    uint16_t ps[16];
    uint16_t p0[16];
    uint16_t p1[16];
    for (int i = 0; i < 16; ++i) {
        ps[i] = static_cast<uint16_t>(soaBlk + i * CH_BLK);
        p0[i] = static_cast<uint16_t>(o0Blk + i);
        p1[i] = static_cast<uint16_t>(o1Blk + i);
    }
    ShStoreVa16(vaT + 15 * 4, ps);
    ShStoreVa16(vaT + 16 * 4, p0);
    ShStoreVa16(vaT + 17 * 4, p1);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void ShL3DeintAndLinearize(
    __ubuf__ uint64_t* vaT, int cur, uint8_t reps, uint16_t dSt3, uint16_t sSt3,
    bool releaseInBuf, event_t evCur) {
    __ubuf__ uint64_t* sIn = vaT + (cur ? 6 : 3) * 4;
    vld_va_reg(VA0, vaT + 0, L128);
    vld_va_reg(VA1, vaT + 0, H128);
    vld_va_reg(VA2, sIn + 0, L128);
    vld_va_reg(VA3, sIn + 0, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt3, sSt3);
    vld_va_reg(VA4, vaT + 4, L128);
    vld_va_reg(VA5, vaT + 4, H128);
    vld_va_reg(VA6, sIn + 4, L128);
    vld_va_reg(VA7, sIn + 4, H128);
    scatter_vnchwconv_b32(VA4, VA6, reps, dSt3, sSt3);
    vld_va_reg(VA0, vaT + 8, L128);
    vld_va_reg(VA1, vaT + 8, H128);
    vld_va_reg(VA2, sIn + 8, L128);
    vld_va_reg(VA3, sIn + 8, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt3, sSt3);
    if (releaseInBuf) {
        SetFlag<HardEvent::V_MTE2>(evCur);
    }
    pipe_barrier(PIPE_V);
    vld_va_reg(VA4, vaT + 36, L128);
    vld_va_reg(VA5, vaT + 36, H128);
    vld_va_reg(VA6, vaT + 48, L128);
    vld_va_reg(VA7, vaT + 48, H128);
    scatter_vnchwconv_b32(VA4, VA6, reps, dSt3, dSt3);
    vld_va_reg(VA0, vaT + 40, L128);
    vld_va_reg(VA1, vaT + 40, H128);
    vld_va_reg(VA2, vaT + 52, L128);
    vld_va_reg(VA3, vaT + 52, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt3, dSt3);
    vld_va_reg(VA4, vaT + 44, L128);
    vld_va_reg(VA5, vaT + 44, H128);
    vld_va_reg(VA6, vaT + 56, L128);
    vld_va_reg(VA7, vaT + 56, H128);
    scatter_vnchwconv_b32(VA4, VA6, reps, dSt3, dSt3);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShL3PackAndStoreTile(
    __ubuf__ uint64_t* vaT, __ubuf__ float* outBuf, __gm__ float* dst,
    int cur, int raw, event_t evCur, bool markReuse) {
    int n8 = (raw + 7) & ~7;
    uint8_t pReps = static_cast<uint8_t>(n8 >> 3);
    uint16_t pdSt = (pReps == 1) ? 0 : 16;
    uint16_t psSt = (pReps == 1) ? 0 : 1;
    __ubuf__ uint64_t* dPk = vaT + (cur ? 17 : 16) * 4;
    vld_va_reg(VA0, dPk, L128);
    vld_va_reg(VA1, dPk, H128);
    vld_va_reg(VA2, vaT + 60, L128);
    vld_va_reg(VA3, vaT + 60, H128);
    scatter_vnchwconv_b32(VA0, VA2, pReps, pdSt, psSt);
    SetFlag<HardEvent::V_MTE3>(evCur);
    WaitFlag<HardEvent::V_MTE3>(evCur);
    ShDmaUb2GmBlk32(dst, outBuf, static_cast<uint16_t>(raw * 2));
    if (markReuse) {
        SetFlag<HardEvent::MTE3_V>(evCur);
    }
}

struct ShL3PpBuffers {
    __ubuf__ float* inB[2];
    __ubuf__ float* outB[2];
    __ubuf__ float* pSoa;
    __ubuf__ uint64_t* vaT;
    __ubuf__ float* pK1;
    uint16_t soaBlk;
    uint16_t in1Blk;
    uint16_t o0Blk;
    uint16_t o1Blk;
};

template <int TILE, int SOA_S, int W_S>
__aicore__ inline void ShL3ProcessTile(
    const ShL3PpBuffers& buf, __gm__ const float* d, __gm__ float* o,
    int64_t start, int64_t end, int tileIdx) {
    int cur = tileIdx & 1;
    int nxt = cur ^ 1;
    event_t evCur = cur ? EVENT_ID1 : EVENT_ID0;
    event_t evNxt = nxt ? EVENT_ID1 : EVENT_ID0;
    int raw = static_cast<int>(((end - start) < TILE) ? (end - start) : TILE);
    int gCount = (raw + 127) & ~127;
    int blocks128 = gCount >> 7;
    WaitFlag<HardEvent::MTE2_V>(evCur);
    if (start + TILE < end) {
        if (tileIdx >= 1) {
            WaitFlag<HardEvent::V_MTE2>(evNxt);
        }
        int64_t ns = start + TILE;
        int nr = static_cast<int>(((end - ns) < TILE) ? (end - ns) : TILE);
        ShLoadTileRaw(buf.inB[nxt], d + ns * 3, nr, (nr + 127) & ~127, evNxt);
    }
    uint16_t dSt3 = (blocks128 == 1) ? 0 : 16;
    uint16_t sSt3 = (blocks128 == 1) ? 0 : 48;
    ShL3DeintAndLinearize(
        buf.vaT, cur, static_cast<uint8_t>(blocks128), dSt3, sSt3,
        start + 2 * TILE < end, evCur);
    if (tileIdx >= 2) {
        WaitFlag<HardEvent::MTE3_V>(evCur);
    }
    ShVecComputeL3K1<SOA_S, W_S>(
        buf.outB[cur], buf.pSoa, buf.pK1, static_cast<uint8_t>(gCount >> 6));
    if (tileIdx == 0) {
        ShL3InitPackAndIn1Va<SOA_S>(
            buf.vaT, buf.soaBlk, buf.in1Blk, buf.o0Blk, buf.o1Blk);
    }
    pipe_barrier(PIPE_V);
    ShL3PackAndStoreTile(
        buf.vaT, buf.outB[cur], o + start * 16, cur, raw, evCur, start + 2 * TILE < end);
}

template <int TILE, int SPAD, int WPAD>
__aicore__ inline void ShRunL3VnLinPp(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int W_S = TILE + WPAD;
    constexpr int SOA_S = TILE + SPAD;
    constexpr uint64_t IN0_B = 0ULL;
    constexpr uint64_t IN1_B = IN0_B + static_cast<uint64_t>(3 * TILE) * 4ULL;
    constexpr uint64_t OUT0_B = (IN1_B + static_cast<uint64_t>(3 * TILE) * 4ULL + 255ULL) & ~255ULL;
    constexpr uint64_t OUT1_B = OUT0_B + static_cast<uint64_t>(16 * TILE) * 4ULL;
    constexpr uint64_t SOA_B = OUT1_B + static_cast<uint64_t>(16 * TILE) * 4ULL;
    constexpr uint64_t VA_B = SOA_B + static_cast<uint64_t>(16 * SOA_S) * 4ULL;
    constexpr uint64_t K1_B = VA_B + 576ULL;

    ShInitVecState();
    ShL3PpBuffers buf{};
    buf.inB[0] = reinterpret_cast<__ubuf__ float*>(IN0_B);
    buf.inB[1] = reinterpret_cast<__ubuf__ float*>(IN1_B);
    buf.outB[0] = reinterpret_cast<__ubuf__ float*>(OUT0_B);
    buf.outB[1] = reinterpret_cast<__ubuf__ float*>(OUT1_B);
    buf.pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    buf.vaT = reinterpret_cast<__ubuf__ uint64_t*>(VA_B);
    buf.pK1 = reinterpret_cast<__ubuf__ float*>(K1_B);
    buf.soaBlk = static_cast<uint16_t>(SOA_B >> 5);
    buf.in1Blk = static_cast<uint16_t>(IN1_B >> 5);
    buf.o0Blk = static_cast<uint16_t>(OUT0_B >> 5);
    buf.o1Blk = static_cast<uint16_t>(OUT1_B >> 5);

    int raw0 = static_cast<int>(((rg.end - rg.begin) < TILE) ? (rg.end - rg.begin) : TILE);
    ShLoadTileRaw(buf.inB[0], d + rg.begin * 3, raw0, (raw0 + 127) & ~127, EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(buf.pSoa, k0, static_cast<uint8_t>(TILE >> 6), 1, 1, 8, 8);
    vector_dup(buf.pK1, k1, 1, 1, 1, 8, 8);
    ShL3InitDeintVaTables<SOA_S>(buf.vaT, buf.soaBlk, static_cast<uint16_t>(IN0_B >> 5));
    ShL3InitLinVaTables<SOA_S>(buf.vaT, buf.soaBlk);

    int tileIdx = 0;
    for (int64_t start = rg.begin; start < rg.end; start += TILE, ++tileIdx) {
        ShL3ProcessTile<TILE, SOA_S, W_S>(buf, d, o, start, rg.end, tileIdx);
    }
}

#endif

}

#endif
