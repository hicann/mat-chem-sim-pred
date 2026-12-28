/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_L4_OVL768_H
#define QIJI_SH_L4_OVL768_H

#include "kunit_sh_vec_poly.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void ShL4InitDeintVa(
    __ubuf__ uint64_t* deT, uint16_t soaBlk, uint16_t chBlk, uint16_t inBlk) {
    uint16_t dBase[3] = {
        static_cast<uint16_t>(soaBlk + 3 * chBlk),
        static_cast<uint16_t>(soaBlk + 1 * chBlk),
        static_cast<uint16_t>(soaBlk + 2 * chBlk)
    };
    int ch = 0;
    uint16_t blkOff = 0;
    for (int k = 0; k < 3; ++k) {
        uint16_t dd[16];
        uint16_t ss[16];
        for (int pair = 0; pair < 8; ++pair) {
            int i0 = pair * 2;
            ss[i0] = static_cast<uint16_t>(inBlk + i0 * 3 + k);
            ss[i0 + 1] = static_cast<uint16_t>(inBlk + (i0 + 1) * 3 + k);
            uint16_t db = static_cast<uint16_t>(dBase[ch] + blkOff);
            dd[i0] = db;
            dd[i0 + 1] = static_cast<uint16_t>(db + 1);
            if (++ch == 3) {
                ch = 0;
                blkOff += 2;
            }
        }
        ShStoreVa16(deT + k * 4, dd);
        ShStoreVa16(deT + (3 + k) * 4, ss);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void ShL4DeintStage(
    __ubuf__ uint64_t* deT, uint8_t reps, uint16_t dSt3, uint16_t sSt3) {
    vld_va_reg(VA0, deT + 0, L128);
    vld_va_reg(VA1, deT + 0, H128);
    vld_va_reg(VA2, deT + 12, L128);
    vld_va_reg(VA3, deT + 12, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt3, sSt3);
    vld_va_reg(VA4, deT + 4, L128);
    vld_va_reg(VA5, deT + 4, H128);
    vld_va_reg(VA6, deT + 16, L128);
    vld_va_reg(VA7, deT + 16, H128);
    scatter_vnchwconv_b32(VA4, VA6, reps, dSt3, sSt3);
    vld_va_reg(VA0, deT + 8, L128);
    vld_va_reg(VA1, deT + 8, H128);
    vld_va_reg(VA2, deT + 20, L128);
    vld_va_reg(VA3, deT + 20, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt3, sSt3);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShL4InitPackTables(
    __ubuf__ uint64_t* dT, __ubuf__ uint64_t* sT, uint16_t soaBlk, uint16_t chBlk) {
    constexpr uint64_t ONE4 = 0x0001000100010001ULL;
    uint64_t d0 = ShPack4U16(0, 200, 25, 225);
    uint64_t d1 = ShPack4U16(50, 250, 75, 275);
    uint64_t d2 = ShPack4U16(100, 300, 125, 325);
    uint64_t d3 = ShPack4U16(150, 350, 175, 375);
    uint16_t chBlkArr[32];
    for (int i = 0; i < 25; ++i) {
        chBlkArr[i] = static_cast<uint16_t>(soaBlk + i * chBlk);
    }
    for (int i = 0; i < 7; ++i) {
        chBlkArr[25 + i] = static_cast<uint16_t>(soaBlk + i * chBlk + 2);
    }
    int c = 0;
    uint16_t qBlk = 0;
    for (int k = 0; k < 25; ++k) {
        dT[k * 4 + 0] = d0;
        dT[k * 4 + 1] = d1;
        dT[k * 4 + 2] = d2;
        dT[k * 4 + 3] = d3;
        d0 += ONE4;
        d1 += ONE4;
        d2 += ONE4;
        d3 += ONE4;
        uint64_t q4 = ShPack4U16(qBlk, qBlk, qBlk, qBlk);
        uint64_t v0 = ShPack4U16(
            chBlkArr[c + 0], chBlkArr[c + 1], chBlkArr[c + 2], chBlkArr[c + 3]) + q4;
        uint64_t v1 = ShPack4U16(
            chBlkArr[c + 4], chBlkArr[c + 5], chBlkArr[c + 6], chBlkArr[c + 7]) + q4;
        sT[k * 4 + 0] = v0;
        sT[k * 4 + 1] = v1;
        sT[k * 4 + 2] = v0 + ONE4;
        sT[k * 4 + 3] = v1 + ONE4;
        c += 8;
        if (c >= 25) {
            c -= 25;
            qBlk += 2;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

__aicore__ inline void ShL4PackStage(
    __ubuf__ uint64_t* dT, __ubuf__ uint64_t* sT, uint8_t reps, uint16_t dSt, uint16_t sSt) {
    for (int k = 0; k < 24; k += 2) {
        vld_va_reg(VA0, dT + k * 4, L128);
        vld_va_reg(VA1, dT + k * 4, H128);
        vld_va_reg(VA2, sT + k * 4, L128);
        vld_va_reg(VA3, sT + k * 4, H128);
        scatter_vnchwconv_b32(VA0, VA2, reps, dSt, sSt);
        vld_va_reg(VA4, dT + (k + 1) * 4, L128);
        vld_va_reg(VA5, dT + (k + 1) * 4, H128);
        vld_va_reg(VA6, sT + (k + 1) * 4, L128);
        vld_va_reg(VA7, sT + (k + 1) * 4, H128);
        scatter_vnchwconv_b32(VA4, VA6, reps, dSt, sSt);
    }
    vld_va_reg(VA0, dT + 24 * 4, L128);
    vld_va_reg(VA1, dT + 24 * 4, H128);
    vld_va_reg(VA2, sT + 24 * 4, L128);
    vld_va_reg(VA3, sT + 24 * 4, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt, sSt);
}

struct ShL4OvlBuffers {
    __ubuf__ float* pIn;
    __ubuf__ float* pOut;
    __ubuf__ float* pSoa;
    __ubuf__ float* pWrk;
    __ubuf__ float* pK1;
    __ubuf__ uint64_t* dT;
    __ubuf__ uint64_t* sT;
    __ubuf__ uint64_t* deT;
    uint16_t chBlk;
    uint16_t soaBlk;
    uint16_t inBlk;
};

template <int MAX_N, int SOA_S, int W_S>
__aicore__ inline void ShL4ProcessTile(
    const ShL4OvlBuffers& buf, __gm__ const float* d, __gm__ float* o,
    int64_t start, int64_t begin, int64_t end) {
    int raw = static_cast<int>(((end - start) < MAX_N) ? (end - start) : MAX_N);
    int gCount = (raw + 127) & ~127;
    int blocks128 = gCount >> 7;
    uint8_t reps = static_cast<uint8_t>(blocks128);
    if (start > begin) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    ShLoadTileRaw(buf.pIn, d + start * 3, raw, gCount, EVENT_ID0);
    if (start == begin) {
        float k0 = ShScalarCoeff::k0;
        float k1 = ShScalarCoeff::k1;
        vector_dup(buf.pSoa, k0, static_cast<uint8_t>(MAX_N >> 6), 1, 1, 8, 8);
        vector_dup(buf.pK1, k1, 1, 1, 1, 8, 8);
        ShL4InitDeintVa(buf.deT, buf.soaBlk, buf.chBlk, buf.inBlk);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ShL4DeintStage(buf.deT, reps, (blocks128 == 1) ? 0 : 16, (blocks128 == 1) ? 0 : 48);
    ShVecComputeL4K1<SOA_S, W_S>(buf.pWrk, buf.pSoa, buf.pK1, static_cast<uint8_t>(gCount >> 6));
    if (start + MAX_N < end) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (start == begin) {
        ShL4InitPackTables(buf.dT, buf.sT, buf.soaBlk, buf.chBlk);
    }
    pipe_barrier(PIPE_V);
    if (start > begin) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    ShL4PackStage(buf.dT, buf.sT, reps, (blocks128 == 1) ? 0 : 400, (blocks128 == 1) ? 0 : 16);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2Gm(o + start * 25, buf.pOut, raw * 25);
    if (start + MAX_N < end) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

__aicore__ inline void ShRunL4Ovl768Vld4(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int MAX_N = 768;
    constexpr int W_S = 776;
    constexpr int SOA_S = 784;
    constexpr uint64_t OUT_B = 0ULL;
    constexpr uint64_t SOA_B = OUT_B + static_cast<uint64_t>(25 * MAX_N) * 4ULL;
    constexpr uint64_t WRK_B = SOA_B + static_cast<uint64_t>(25 * SOA_S) * 4ULL;
    constexpr uint64_t DTAB_B = WRK_B + static_cast<uint64_t>(8 * W_S) * 4ULL;
    constexpr uint64_t STAB_B = DTAB_B + 800ULL;
    constexpr uint64_t DEVA_B = STAB_B + 800ULL;
    constexpr uint64_t K1_B = DEVA_B + 192ULL;

    ShInitVecState();
    ShL4OvlBuffers buf{};
    buf.pIn = reinterpret_cast<__ubuf__ float*>(WRK_B);
    buf.pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    buf.pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    buf.pWrk = reinterpret_cast<__ubuf__ float*>(WRK_B);
    buf.pK1 = reinterpret_cast<__ubuf__ float*>(K1_B);
    buf.dT = reinterpret_cast<__ubuf__ uint64_t*>(DTAB_B);
    buf.sT = reinterpret_cast<__ubuf__ uint64_t*>(STAB_B);
    buf.deT = reinterpret_cast<__ubuf__ uint64_t*>(DEVA_B);
    buf.chBlk = static_cast<uint16_t>((static_cast<uint64_t>(SOA_S) * 4ULL) >> 5);
    buf.soaBlk = static_cast<uint16_t>(SOA_B >> 5);
    buf.inBlk = static_cast<uint16_t>(WRK_B >> 5);

    for (int64_t start = rg.begin; start < rg.end; start += MAX_N) {
        ShL4ProcessTile<MAX_N, SOA_S, W_S>(buf, d, o, start, rg.begin, rg.end);
    }
}

#endif

}

#endif
