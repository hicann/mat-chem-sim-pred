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

#include <cstdint>

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {

struct Plan1_64 {
    static constexpr uint32_t LMAX = 1u, TILE_ROWS = 64u, F = 4u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 65664u, PAD_OUT = 1792u, N1_BUF = 1536u;
    static constexpr uint32_t Y0 = 65824u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x000F000Fu, PMASK_FULL_REPS = 0u;
    static constexpr uint32_t PMASK_TAIL_OFF = 65536u, CMP_GE = 768u, CMP_LE = 1024u, CMP_AND = 1280u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 2528u, IN_Y = 3040u, IN_Z = 66528u;
    static constexpr uint32_t AMAX_T0 = 67040u, AMAX_T1 = 132672u, AMAX_T2 = 132096u;
    static constexpr uint32_t X2 = 66272u, Y2 = 67040u, Z2 = 1792u, RHO2 = 2048u;
    static constexpr uint32_t R2 = 66272u, SQRT_R2 = 66784u, K1 = 2784u, Y1 = 67040u;
    static constexpr uint32_t Y2O = 132672u, Y3 = 132096u;
    static constexpr uint32_t SRC_VA[16] = {
        65824u, 67040u, 132672u, 132096u, 65568u, 65632u, 65664u, 65696u,
        65728u, 65760u, 65792u, 65856u, 65888u, 65920u, 65952u, 65984u
    };
    static constexpr uint32_t DST_VA[16] = {
        1792u, 1824u, 1856u, 1888u, 1920u, 1952u, 1984u, 2016u,
        2048u, 2080u, 2112u, 2144u, 2176u, 2208u, 2240u, 2272u
    };
};

struct Plan1_256 {
    static constexpr uint32_t LMAX = 1u, TILE_ROWS = 256u, F = 4u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 66048u, PAD_OUT = 4096u, N1_BUF = 3840u;
    static constexpr uint32_t Y0 = 69600u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x000F000Fu, PMASK_FULL_REPS = 2u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 3072u, CMP_LE = 3328u, CMP_AND = 3584u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 66304u, IN_Y = 6400u, IN_Z = 7424u;
    static constexpr uint32_t AMAX_T0 = 67392u, AMAX_T1 = 70752u, AMAX_T2 = 135424u;
    static constexpr uint32_t X2 = 8448u, Y2 = 4096u, Z2 = 71808u, RHO2 = 68480u;
    static constexpr uint32_t R2 = 8448u, SQRT_R2 = 5216u, K1 = 4096u, Y1 = 67392u;
    static constexpr uint32_t Y2O = 70752u, Y3 = 135424u;
    static constexpr uint32_t SRC_VA[16] = {
        69600u, 67392u, 70752u, 135424u, 65536u, 65568u, 65600u, 65664u,
        65696u, 65728u, 65760u, 65824u, 65888u, 65920u, 65952u, 65984u
    };
    static constexpr uint32_t DST_VA[16] = {
        4096u, 4128u, 4160u, 4192u, 4224u, 4256u, 4288u, 4320u,
        4352u, 4384u, 4416u, 4448u, 4480u, 4512u, 4544u, 4576u
    };
};

struct Plan1_1024 {
    static constexpr uint32_t LMAX = 1u, TILE_ROWS = 1024u, F = 4u, IS_STREAM = 1u;
    static constexpr uint32_t USE_2PASS = 1u, VA_AFTER_W6 = 1u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 0u, PAD_OUT = 143360u, N1_BUF = 88288u;
    static constexpr uint32_t Y0 = 83424u, Y0_DUP_REPS = 16u, PMASK_VAL = 0x000F000Fu, PMASK_FULL_REPS = 4u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 87520u, CMP_LE = 87776u, CMP_AND = 88032u;
    static constexpr uint32_t D_TX = 66560u, D_TY = 70752u, D_TZ = 74944u, HALF_ROWS = 512u;
    static constexpr uint32_t HALF_VA_OFF = 2048u, HALF_OUT_OFF = 8192u, FULL_STORE_BLKS = 512u;
    static constexpr uint32_t IN_X = 152032u, IN_Y = 156128u, IN_Z = 160224u;
    static constexpr uint32_t AMAX_T0 = 70848u, AMAX_T1 = 66624u, AMAX_T2 = 75072u;
    static constexpr uint32_t X2 = 75072u, Y2 = 66624u, Z2 = 79296u, RHO2 = 143552u;
    static constexpr uint32_t R2 = 70848u, SQRT_R2 = 164320u, K1 = 147680u, Y1 = 70848u;
    static constexpr uint32_t Y2O = 66624u, Y3 = 75072u;
    static constexpr uint32_t SRC_VA[16] = {
        83424u, 70848u, 66624u, 75072u, 65536u, 65568u, 65632u, 65664u,
        65696u, 65760u, 65792u, 65824u, 65888u, 65920u, 65952u, 65984u
    };
    static constexpr uint32_t DST_VA[16] = {
        143360u, 143392u, 143424u, 143456u, 143488u, 143520u, 143552u, 143584u,
        143616u, 143648u, 143680u, 143712u, 143744u, 143776u, 143808u, 143840u
    };
};

struct Plan2_64 {
    static constexpr uint32_t LMAX = 2u, TILE_ROWS = 64u, F = 9u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 65664u, PAD_OUT = 1792u, N1_BUF = 1536u;
    static constexpr uint32_t Y0 = 134080u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x01FF01FFu, PMASK_FULL_REPS = 0u;
    static constexpr uint32_t PMASK_TAIL_OFF = 65536u, CMP_GE = 768u, CMP_LE = 1024u, CMP_AND = 1280u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 66336u, IN_Y = 66592u, IN_Z = 1824u;
    static constexpr uint32_t AMAX_T0 = 134624u, AMAX_T1 = 67776u, AMAX_T2 = 68640u;
    static constexpr uint32_t X2 = 2336u, Y2 = 2592u, Z2 = 3616u, XY = 2912u;
    static constexpr uint32_t RHO2 = 66848u, DX2 = 66048u, C21_XY = 68640u, R2 = 67104u;
    static constexpr uint32_t C22_DX2 = 2592u, SQRT_R2 = 68128u, INV_R2 = 2336u, INV_R = 2080u;
    static constexpr uint32_t Y4 = 133504u, Y8 = 65792u, Y2O = 67776u, Y3 = 68640u;
    static constexpr uint32_t Y6 = 69216u, Y1 = 134624u, S21 = 3296u, Y5 = 66848u;
    static constexpr uint32_t Y7 = 67488u;
    static constexpr uint32_t SRC_VA[16] = {
        134080u, 134624u, 67776u, 68640u, 133504u, 66848u, 69216u, 67488u,
        65792u, 65536u, 65600u, 65664u, 65696u, 65760u, 65856u, 65888u
    };
    static constexpr uint32_t DST_VA[16] = {
        1792u, 1824u, 1856u, 1888u, 1920u, 1952u, 1984u, 2016u,
        2048u, 2080u, 2112u, 2144u, 2176u, 2208u, 2240u, 2272u
    };
};

struct Plan2_128 {
    static constexpr uint32_t LMAX = 2u, TILE_ROWS = 128u, F = 9u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 65792u, PAD_OUT = 2560u, N1_BUF = 2304u;
    static constexpr uint32_t Y0 = 67648u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x01FF01FFu, PMASK_FULL_REPS = 1u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 1536u, CMP_LE = 1792u, CMP_AND = 2048u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 5056u, IN_Y = 3264u, IN_Z = 5568u;
    static constexpr uint32_t AMAX_T0 = 69408u, AMAX_T1 = 137120u, AMAX_T2 = 136448u;
    static constexpr uint32_t X2 = 69952u, Y2 = 67136u, Z2 = 66496u, XY = 65984u;
    static constexpr uint32_t RHO2 = 4288u, DX2 = 6080u, C21_XY = 6592u, R2 = 68800u;
    static constexpr uint32_t C22_DX2 = 65984u, SQRT_R2 = 6080u, INV_R2 = 3776u, INV_R = 68800u;
    static constexpr uint32_t Y4 = 70528u, Y8 = 135680u, Y2O = 137120u, Y3 = 136448u;
    static constexpr uint32_t Y6 = 137664u, Y1 = 69408u, S21 = 2560u, Y5 = 68192u;
    static constexpr uint32_t Y7 = 69952u;
    static constexpr uint32_t SRC_VA[16] = {
        67648u, 69408u, 137120u, 136448u, 70528u, 68192u, 137664u, 69952u,
        135680u, 65568u, 65664u, 65696u, 65728u, 65760u, 65888u, 66016u
    };
    static constexpr uint32_t DST_VA[16] = {
        2560u, 2592u, 2624u, 2656u, 2688u, 2720u, 2752u, 2784u,
        2816u, 2848u, 2880u, 2912u, 2944u, 2976u, 3008u, 3040u
    };
};

struct Plan2_896 {
    static constexpr uint32_t LMAX = 2u, TILE_ROWS = 896u, F = 9u, IS_STREAM = 1u;
    static constexpr uint32_t USE_2PASS = 1u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 1u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 0u, PAD_OUT = 141824u, N1_BUF = 103520u;
    static constexpr uint32_t Y0 = 80928u, Y0_DUP_REPS = 14u, PMASK_VAL = 0x01FF01FFu, PMASK_FULL_REPS = 3u;
    static constexpr uint32_t PMASK_TAIL_OFF = 66304u, CMP_GE = 102752u, CMP_LE = 103008u, CMP_AND = 103264u;
    static constexpr uint32_t D_TX = 66560u, D_TY = 70240u, D_TZ = 73920u, HALF_ROWS = 448u;
    static constexpr uint32_t HALF_VA_OFF = 1792u, HALF_OUT_OFF = 16128u, FULL_STORE_BLKS = 1008u;
    static constexpr uint32_t IN_X = 141920u, IN_Y = 152928u, IN_Z = 145504u;
    static constexpr uint32_t AMAX_T0 = 91968u, AMAX_T1 = 66432u, AMAX_T2 = 99168u;
    static constexpr uint32_t X2 = 156512u, Y2 = 149088u, Z2 = 160096u, XY = 70048u;
    static constexpr uint32_t RHO2 = 84576u, DX2 = 73664u, C21_XY = 163680u, R2 = 99168u;
    static constexpr uint32_t C22_DX2 = 156512u, SQRT_R2 = 95584u, INV_R2 = 149088u, INV_R = 167264u;
    static constexpr uint32_t Y4 = 77280u, Y8 = 73664u, Y2O = 66432u, Y3 = 99168u;
    static constexpr uint32_t Y6 = 70048u, Y1 = 91968u, S21 = 149088u, Y5 = 88192u;
    static constexpr uint32_t Y7 = 84576u;
    static constexpr uint32_t SRC_VA[16] = {
        80928u, 91968u, 66432u, 99168u, 77280u, 88192u, 70048u, 84576u,
        73664u, 65536u, 65600u, 65696u, 65728u, 65760u, 65792u, 65824u
    };
    static constexpr uint32_t DST_VA[16] = {
        141824u, 141856u, 141888u, 141920u, 141952u, 141984u, 142016u, 142048u,
        142080u, 142112u, 142144u, 142176u, 142208u, 142240u, 142272u, 142304u
    };
};

struct Plan3_64 {
    static constexpr uint32_t LMAX = 3u, TILE_ROWS = 64u, F = 16u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 65536u, PAD_OUT = 0u, N1_BUF = 4864u;
    static constexpr uint32_t Y0 = 67552u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x00000000u, PMASK_FULL_REPS = 0u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 4096u, CMP_LE = 4352u, CMP_AND = 4608u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 67008u, IN_Y = 66752u, IN_Z = 134080u;
    static constexpr uint32_t AMAX_T0 = 135104u, AMAX_T1 = 69728u, AMAX_T2 = 132128u;
    static constexpr uint32_t X2 = 5696u, Y2 = 5440u, Z2 = 6720u, XY = 131872u;
    static constexpr uint32_t RHO2 = 132928u, DX2 = 69440u, C21_XY = 7744u, R2 = 67296u;
    static constexpr uint32_t C22_DX2 = 5184u, SQRT_R2 = 69184u, INV_R2 = 132416u, C3B = 68672u;
    static constexpr uint32_t INV_R = 6336u, P30 = 132672u, Y4 = 69440u, Y8 = 65664u;
    static constexpr uint32_t A33 = 68928u, A31_BASE = 133184u, Y2O = 69728u, Y3 = 132128u;
    static constexpr uint32_t Y6 = 66464u, T3A = 133824u, T3B = 131872u, P30N = 70080u;
    static constexpr uint32_t Y1 = 135104u, Y9 = 67840u, Y15 = 69184u, A31 = 7456u;
    static constexpr uint32_t S30 = 5984u, S21 = 6336u, S32 = 7040u, Y5 = 66208u;
    static constexpr uint32_t Y7 = 133824u, Y10 = 65920u, Y14 = 133472u, Y11 = 68096u;
    static constexpr uint32_t Y13 = 68384u, Y12 = 134368u;
    static constexpr uint32_t SRC_VA[16] = {
        67552u, 135104u, 69728u, 132128u, 69440u, 66208u, 66464u, 133824u,
        65664u, 67840u, 65920u, 68096u, 134368u, 68384u, 133472u, 69184u
    };
    static constexpr uint32_t DST_VA[16] = {
        0u, 32u, 64u, 96u, 128u, 160u, 192u, 224u,
        256u, 288u, 320u, 352u, 384u, 416u, 448u, 480u
    };
};

struct Plan3_256 {
    static constexpr uint32_t LMAX = 3u, TILE_ROWS = 256u, F = 16u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 65536u, PAD_OUT = 0u, N1_BUF = 17152u;
    static constexpr uint32_t Y0 = 71040u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x00000000u, PMASK_FULL_REPS = 0u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 16384u, CMP_LE = 16640u, CMP_AND = 16896u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 144768u, IN_Y = 25984u, IN_Z = 27008u;
    static constexpr uint32_t AMAX_T0 = 69984u, AMAX_T1 = 77376u, AMAX_T2 = 65728u;
    static constexpr uint32_t X2 = 76352u, Y2 = 143680u, Z2 = 136256u, XY = 139392u;
    static constexpr uint32_t RHO2 = 68928u, DX2 = 23872u, C21_XY = 19520u, R2 = 24928u;
    static constexpr uint32_t C22_DX2 = 137280u, SQRT_R2 = 77376u, INV_R2 = 23872u, C3B = 135232u;
    static constexpr uint32_t INV_R = 139392u, P30 = 18496u, Y4 = 134176u, Y8 = 66848u;
    static constexpr uint32_t A33 = 143680u, A31_BASE = 75328u, Y2O = 77376u, Y3 = 65728u;
    static constexpr uint32_t Y6 = 72096u, T3A = 20576u, T3B = 28096u, P30N = 145856u;
    static constexpr uint32_t Y1 = 69984u, Y9 = 141536u, Y15 = 143680u, A31 = 21600u;
    static constexpr uint32_t S30 = 67904u, S21 = 22624u, S32 = 17440u, Y5 = 146912u;
    static constexpr uint32_t Y7 = 74240u, Y10 = 73152u, Y14 = 138336u, Y11 = 142592u;
    static constexpr uint32_t Y13 = 140448u, Y12 = 139392u;
    static constexpr uint32_t SRC_VA[16] = {
        71040u, 69984u, 77376u, 65728u, 134176u, 146912u, 72096u, 74240u,
        66848u, 141536u, 73152u, 142592u, 139392u, 140448u, 138336u, 143680u
    };
    static constexpr uint32_t DST_VA[16] = {
        0u, 32u, 64u, 96u, 128u, 160u, 192u, 224u,
        256u, 288u, 320u, 352u, 384u, 416u, 448u, 480u
    };
};

struct Plan3_896 {
    static constexpr uint32_t LMAX = 3u, TILE_ROWS = 896u, F = 16u, IS_STREAM = 1u;
    static constexpr uint32_t USE_2PASS = 1u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 1u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 0u, PAD_OUT = 0u, N1_BUF = 127680u;
    static constexpr uint32_t Y0 = 192480u, Y0_DUP_REPS = 14u, PMASK_VAL = 0x00000000u, PMASK_FULL_REPS = 0u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 126912u, CMP_LE = 127168u, CMP_AND = 127424u;
    static constexpr uint32_t D_TX = 65536u, D_TY = 69216u, D_TZ = 72896u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 141888u, IN_Y = 170816u, IN_Z = 174400u;
    static constexpr uint32_t AMAX_T0 = 152640u, AMAX_T1 = 108864u, AMAX_T2 = 65536u;
    static constexpr uint32_t X2 = 105280u, Y2 = 152640u, Z2 = 177984u, XY = 83616u;
    static constexpr uint32_t RHO2 = 76352u, DX2 = 149056u, C21_XY = 181568u, R2 = 152640u;
    static constexpr uint32_t C22_DX2 = 185152u, SQRT_R2 = 108864u, INV_R2 = 149056u, C3B = 188736u;
    static constexpr uint32_t INV_R = 72768u, P30 = 98112u, Y4 = 69152u, Y8 = 119712u;
    static constexpr uint32_t A33 = 145472u, A31_BASE = 101696u, Y2O = 108864u, Y3 = 65536u;
    static constexpr uint32_t Y6 = 87232u, T3A = 185152u, T3B = 90880u, P30N = 181568u;
    static constexpr uint32_t Y1 = 152640u, Y9 = 94496u, Y15 = 163552u, A31 = 167168u;
    static constexpr uint32_t S30 = 72768u, S21 = 177984u, S32 = 159904u, Y5 = 116096u;
    static constexpr uint32_t Y7 = 79968u, Y10 = 123328u, Y14 = 83616u, Y11 = 112480u;
    static constexpr uint32_t Y13 = 90880u, Y12 = 156288u;
    static constexpr uint32_t SRC_VA[16] = {
        192480u, 152640u, 108864u, 65536u, 69152u, 116096u, 87232u, 79968u,
        119712u, 94496u, 123328u, 112480u, 156288u, 90880u, 83616u, 163552u
    };
    static constexpr uint32_t DST_VA[16] = {
        0u, 32u, 64u, 96u, 128u, 160u, 192u, 224u,
        256u, 288u, 320u, 352u, 384u, 416u, 448u, 480u
    };
};

}  // namespace ylm_v14
#endif  // __DAV_C220_VEC__
