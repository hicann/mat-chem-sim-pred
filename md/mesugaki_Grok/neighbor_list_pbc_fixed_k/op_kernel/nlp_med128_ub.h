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

namespace neighbor_v5 {

namespace med128_ub {
static constexpr uint32_t BOX = 0x0000u;
static constexpr uint32_t M0 = 0x0200u;
static constexpr uint32_t M1 = 0x0240u;
static constexpr uint32_t M2 = 0x0280u;
static constexpr uint32_t CMP_PTR = 0x0300u;
static constexpr uint32_t POSINF = 0x0400u;
static constexpr uint32_t NEGINF = 0x0500u;
static constexpr uint32_t NEG1 = 0x0600u;
static constexpr uint32_t M_EVEN = 0x0700u;
static constexpr uint32_t M_ODD = 0x0A00u;
static constexpr uint32_t SHIFT1 = 0x0D00u;
static constexpr uint32_t SPARE0 = 0x0F00u;
static constexpr uint32_t RAW_POS = 0x1000u;
static constexpr uint32_t IDX_I32 = 0x1600u;
static constexpr uint32_t PXH = 0x1800u;
static constexpr uint32_t PYH = 0x1A00u;
static constexpr uint32_t PZH = 0x1C00u;
static constexpr uint32_t UH0 = 0x1E00u;
static constexpr uint32_t UH1 = 0x2000u;
static constexpr uint32_t UH2 = 0x2200u;
static constexpr uint32_t PXL = 0x2400u;
static constexpr uint32_t PYL = 0x2600u;
static constexpr uint32_t PZL = 0x2800u;
static constexpr uint32_t UL0 = 0x2A00u;
static constexpr uint32_t UL1 = 0x2C00u;
static constexpr uint32_t UL2 = 0x2E00u;
static constexpr uint32_t NPXH = 0x3000u;
static constexpr uint32_t NPYH = 0x4000u;
static constexpr uint32_t NPZH = 0x5000u;
static constexpr uint32_t NUH0 = 0x6000u;
static constexpr uint32_t NUH1 = 0x7000u;
static constexpr uint32_t NUH2 = 0x8000u;
static constexpr uint32_t CMP_NOTSELF = 0x9000u;
static constexpr uint32_t CMP_SURV = 0x9200u;
static constexpr uint32_t CMP_HALF = 0x9400u;
static constexpr uint32_t CMP0 = 0x9600u;
static constexpr uint32_t CMP1 = 0x9800u;
static constexpr uint32_t CMP2 = 0x9A00u;
static constexpr uint32_t CMP_EXP = 0x9C00u;
static constexpr uint32_t CMP_SCR = 0x9E00u;
static constexpr uint32_t W0 = 0xA000u;
static constexpr uint32_t W1 = 0xD000u;
static constexpr uint32_t W2 = 0x10000u;
static constexpr uint32_t W3 = 0x13000u;
static constexpr uint32_t W4 = 0x16000u;
static constexpr uint32_t W5 = 0x19000u;
static constexpr uint32_t W6 = 0x1C000u;
static constexpr uint32_t W7 = 0x1F000u;
static constexpr uint32_t SORT_A = W0;
static constexpr uint32_t SORT_B = W2;
static constexpr uint32_t NEGD = W4;
static constexpr uint32_t S_IDX = W5;
static constexpr uint32_t RF_FI = 0x10000u;
static constexpr uint32_t RF_FJ = 0x11000u;
static constexpr uint32_t RF_IBYTE = 0x12000u;
static constexpr uint32_t RF_JBYTE = 0x13000u;
static constexpr uint32_t RF_OUTD = 0x14000u;
static constexpr uint32_t RF_DXH = 0x15000u;
static constexpr uint32_t RF_DYH = 0x16000u;
static constexpr uint32_t RF_DZH = 0x17000u;
static constexpr uint32_t RF_DXL = 0x18000u;
static constexpr uint32_t RF_DYL = 0x19000u;
static constexpr uint32_t RF_DZL = 0x1A000u;
static constexpr uint32_t RF_K0 = 0x1B000u;
static constexpr uint32_t RF_K1 = 0x1C000u;
static constexpr uint32_t RF_K2 = 0x1D000u;
static constexpr uint32_t RF_A0 = 0x1E000u;
static constexpr uint32_t RF_A1 = 0x22000u;
static constexpr uint32_t RF_A2 = 0x23000u;
static constexpr uint32_t RF_A3 = 0x24000u;
static constexpr uint32_t RF_A4 = 0x25000u;
static constexpr uint32_t RF_A5 = 0x26000u;
static constexpr uint32_t RF_A6 = 0x27000u;
static constexpr uint32_t OUT_IDX = 0x28000u;
static constexpr uint32_t OUT_DIST = 0x2B000u;
static constexpr uint32_t OUT_NUM = 0x2E000u;
static constexpr uint32_t SHIFTR1 = 0x2E200u;
static constexpr uint32_t SHIFTR2 = 0x2E300u;
static constexpr uint32_t SHIFTR4 = 0x2E400u;
static constexpr uint32_t ZERO_V = 0x2E500u;
static constexpr uint32_t UB_ROW_VCNT = 0x2E600u;
static constexpr uint32_t UB_ROW_HI = 0x2E680u;
static constexpr uint32_t UB_ACT_ROWS = 0x2E700u;
static constexpr uint32_t UB_ROW_OFF = 0x2E780u;
static constexpr uint32_t UB_NEW_VAL = 0x2E800u;
static constexpr uint32_t UB_ROW_CANDM = 0x2E880u;
static_assert(UB_ROW_CANDM + 512u <= MAX_UB_BYTES, "Med128 UB overflow");
static_assert(UL2 + 512u <= 65536u, "Med128 vgather source must be < 64 KiB");
}  // namespace med128_ub

struct Med128Ctx {
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int64_t bufBaseG;
    int32_t b;
    int32_t N;
    int32_t K;
    int32_t nPad;
    int32_t rowStride;
    int32_t maxOutAtoms;
    int32_t bufCnt;
    int32_t iBase;
    int32_t qb;
    float halfBand48;
    uint8_t nReps;
    bool didFastWrap;
    bool vecPackK;
    bool didPreWrap48;
    bool hugeWrap;
    bool anyRej;
    bool survOnly;
};

}  // namespace neighbor_v5
