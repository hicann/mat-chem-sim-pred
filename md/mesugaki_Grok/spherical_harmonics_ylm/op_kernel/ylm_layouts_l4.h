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

struct Plan4_64 {
    static constexpr uint32_t LMAX = 4u, TILE_ROWS = 64u, F = 25u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 65792u, PAD_OUT = 1792u, N1_BUF = 1536u;
    static constexpr uint32_t Y0 = 71648u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x01FFFFFFu, PMASK_FULL_REPS = 1u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 768u, CMP_LE = 1024u, CMP_AND = 1280u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 67840u, IN_Y = 68096u, IN_Z = 1792u;
    static constexpr uint32_t AMAX_T0 = 69888u, AMAX_T1 = 139424u, AMAX_T2 = 137760u;
    static constexpr uint32_t X2 = 73216u, Y2 = 69888u, Z2 = 69632u, XY = 4576u;
    static constexpr uint32_t RHO2 = 2816u, DX2 = 2304u, C21_XY = 73728u, R2 = 6144u;
    static constexpr uint32_t C22_DX2 = 70144u, SQRT_R2 = 72704u, INV_R2 = 68352u, C3B = 68608u;
    static constexpr uint32_t INV_R = 6144u, P30 = 2048u, Y4 = 138880u, Y8 = 138624u;
    static constexpr uint32_t A33 = 68864u, A31_BASE = 2560u, A42_BASE = 69376u, RHO2N = 69120u;
    static constexpr uint32_t Y2O = 139424u, Y3 = 137760u, Y6 = 138336u, T3A = 3072u;
    static constexpr uint32_t T3B = 3360u, P30N = 2304u, RHO2N2 = 4832u, Y8SQ = 70464u;
    static constexpr uint32_t Y4SQ = 70720u, Y4Y8 = 5120u, Y1 = 69888u, Y9 = 140608u;
    static constexpr uint32_t Y15 = 66496u, A31 = 70144u, P42 = 72704u, P30N2 = 67552u;
    static constexpr uint32_t S30 = 65952u, S21 = 5408u, S32 = 3712u, S43 = 4288u;
    static constexpr uint32_t S41 = 68352u, Y16 = 73728u, Y8M4 = 4576u, Y5 = 67296u;
    static constexpr uint32_t Y7 = 71008u, Y10 = 73216u, Y14 = 70720u, Y11 = 138016u;
    static constexpr uint32_t Y13 = 66752u, Y12 = 139168u, Y17 = 67008u, Y23 = 137472u;
    static constexpr uint32_t A42 = 3968u, A41 = 3360u, Y24 = 74816u, Y18 = 66208u;
    static constexpr uint32_t Y22 = 70464u, Y19 = 74272u, Y21 = 72160u, Y20 = 139968u;
    static constexpr uint32_t SRC_VA[32] = {
        71648u, 69888u, 139424u, 137760u, 138880u, 67296u, 138336u, 71008u,
        138624u, 140608u, 73216u, 138016u, 139168u, 66752u, 70720u, 66496u,
        73728u, 67008u, 66208u, 74272u, 139968u, 72160u, 70464u, 137472u,
        74816u, 138336u, 138880u, 67296u, 138016u, 71008u, 138624u, 139168u
    };
    static constexpr uint32_t DST_VA[32] = {
        1792u, 1824u, 1920u, 1952u, 2048u, 2080u, 2176u, 2208u,
        2304u, 2336u, 2432u, 2464u, 2560u, 2592u, 2688u, 2720u,
        1856u, 1888u, 1984u, 2016u, 2112u, 2144u, 2240u, 2272u,
        2368u, 2400u, 2496u, 2528u, 2624u, 2656u, 2752u, 2784u
    };
};

struct Plan4_128 {
    static constexpr uint32_t LMAX = 4u, TILE_ROWS = 128u, F = 25u, IS_STREAM = 0u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 0u, MASK_OFF = 66048u, PAD_OUT = 2560u, N1_BUF = 2304u;
    static constexpr uint32_t Y0 = 75808u, Y0_DUP_REPS = 1u, PMASK_VAL = 0x01FFFFFFu, PMASK_FULL_REPS = 2u;
    static constexpr uint32_t PMASK_TAIL_OFF = 0u, CMP_GE = 1536u, CMP_LE = 1792u, CMP_AND = 2048u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 0u;
    static constexpr uint32_t HALF_VA_OFF = 0u, HALF_OUT_OFF = 0u, FULL_STORE_BLKS = 0u;
    static constexpr uint32_t IN_X = 2560u, IN_Y = 6912u, IN_Z = 3072u;
    static constexpr uint32_t AMAX_T0 = 70976u, AMAX_T1 = 147872u, AMAX_T2 = 144544u;
    static constexpr uint32_t X2 = 67232u, Y2 = 73120u, Z2 = 67744u, XY = 69888u;
    static constexpr uint32_t RHO2 = 9632u, DX2 = 8608u, C21_XY = 9120u, R2 = 4256u;
    static constexpr uint32_t C22_DX2 = 73120u, SQRT_R2 = 8608u, INV_R2 = 5280u, C3B = 4768u;
    static constexpr uint32_t INV_R = 69888u, P30 = 72608u, Y4 = 148960u, Y8 = 145120u;
    static constexpr uint32_t A33 = 72096u, A31_BASE = 4256u, A42_BASE = 66208u, RHO2N = 66720u;
    static constexpr uint32_t Y2O = 147872u, Y3 = 144544u, Y6 = 146816u, T3A = 3648u;
    static constexpr uint32_t T3B = 9120u, P30N = 8608u, RHO2N2 = 7584u, Y8SQ = 69344u;
    static constexpr uint32_t Y4SQ = 74208u, Y4Y8 = 78464u, Y1 = 70976u, Y9 = 148416u;
    static constexpr uint32_t Y15 = 70432u, A31 = 76864u, P42 = 73120u, P30N2 = 67232u;
    static constexpr uint32_t S30 = 5280u, S21 = 8096u, S32 = 6368u, S43 = 5824u;
    static constexpr uint32_t S41 = 72096u, Y16 = 147360u, Y8M4 = 4768u, Y5 = 77920u;
    static constexpr uint32_t Y7 = 75264u, Y10 = 76352u, Y14 = 71520u, Y11 = 145664u;
    static constexpr uint32_t Y13 = 68288u, Y12 = 78464u, Y17 = 74752u, Y23 = 69344u;
    static constexpr uint32_t A42 = 10208u, A41 = 8608u, Y24 = 144032u, Y18 = 77408u;
    static constexpr uint32_t Y22 = 76864u, Y19 = 68800u, Y21 = 73664u, Y20 = 146272u;
    static constexpr uint32_t SRC_VA[32] = {
        75808u, 70976u, 147872u, 144544u, 148960u, 77920u, 146816u, 75264u,
        145120u, 148416u, 76352u, 145664u, 78464u, 68288u, 71520u, 70432u,
        147360u, 74752u, 77408u, 68800u, 146272u, 73664u, 76864u, 69344u,
        144032u, 75808u, 78464u, 145664u, 70432u, 70976u, 146816u, 148960u
    };
    static constexpr uint32_t DST_VA[32] = {
        2560u, 2592u, 2688u, 2720u, 2816u, 2848u, 2944u, 2976u,
        3072u, 3104u, 3200u, 3232u, 3328u, 3360u, 3456u, 3488u,
        2624u, 2656u, 2752u, 2784u, 2880u, 2912u, 3008u, 3040u,
        3136u, 3168u, 3264u, 3296u, 3392u, 3424u, 3520u, 3552u
    };
};

struct Plan4_576 {
    static constexpr uint32_t LMAX = 4u, TILE_ROWS = 576u, F = 25u, IS_STREAM = 1u;
    static constexpr uint32_t USE_2PASS = 0u, VA_AFTER_W6 = 0u, VA_AFTER_W7 = 0u;
    static constexpr uint32_t UB_IN = 131072u, MASK_OFF = 66688u, PAD_OUT = 137984u, N1_BUF = 130592u;
    static constexpr uint32_t Y0 = 73952u, Y0_DUP_REPS = 9u, PMASK_VAL = 0x01FFFFFFu, PMASK_FULL_REPS = 4u;
    static constexpr uint32_t PMASK_TAIL_OFF = 66560u, CMP_GE = 129824u, CMP_LE = 130080u, CMP_AND = 130336u;
    static constexpr uint32_t D_TX = 0u, D_TY = 0u, D_TZ = 0u, HALF_ROWS = 288u;
    static constexpr uint32_t HALF_VA_OFF = 1152u, HALF_OUT_OFF = 28800u, FULL_STORE_BLKS = 1800u;
    static constexpr uint32_t IN_X = 137984u, IN_Y = 140288u, IN_Z = 147200u;
    static constexpr uint32_t AMAX_T0 = 120224u, AMAX_T1 = 99392u, AMAX_T2 = 69312u;
    static constexpr uint32_t X2 = 90112u, Y2 = 151808u, Z2 = 154112u, XY = 69312u;
    static constexpr uint32_t RHO2 = 83200u, DX2 = 156416u, C21_XY = 161024u, R2 = 151808u;
    static constexpr uint32_t C22_DX2 = 165632u, SQRT_R2 = 156416u, INV_R2 = 163328u, C3B = 158720u;
    static constexpr uint32_t INV_R = 144896u, P30 = 151808u, Y4 = 110944u, Y8 = 108640u;
    static constexpr uint32_t A33 = 87808u, A31_BASE = 149504u, A42_BASE = 80896u, RHO2N = 142592u;
    static constexpr uint32_t Y2O = 99392u, Y3 = 69312u, Y6 = 76256u, T3A = 181920u;
    static constexpr uint32_t T3B = 156416u, P30N = 85504u, RHO2N2 = 117888u, Y8SQ = 106336u;
    static constexpr uint32_t Y4SQ = 104032u, Y4Y8 = 174944u, Y1 = 120224u, Y9 = 122528u;
    static constexpr uint32_t Y15 = 92448u, A31 = 186816u, P42 = 87808u, P30N2 = 179584u;
    static constexpr uint32_t S30 = 170304u, S21 = 189376u, S32 = 172640u, S43 = 167968u;
    static constexpr uint32_t S41 = 158720u, Y16 = 78560u, Y8M4 = 184224u, Y5 = 90112u;
    static constexpr uint32_t Y7 = 127520u, Y10 = 113280u, Y14 = 115584u, Y11 = 83200u;
    static constexpr uint32_t Y13 = 67008u, Y12 = 97088u, Y17 = 85504u, Y23 = 94752u;
    static constexpr uint32_t A42 = 177248u, A41 = 191936u, Y24 = 124832u, Y18 = 104032u;
    static constexpr uint32_t Y22 = 101696u, Y19 = 87808u, Y21 = 71616u, Y20 = 117888u;
    static constexpr uint32_t SRC_VA[32] = {
        73952u, 120224u, 99392u, 69312u, 110944u, 90112u, 76256u, 127520u,
        108640u, 122528u, 113280u, 83200u, 97088u, 67008u, 115584u, 92448u,
        78560u, 85504u, 104032u, 87808u, 117888u, 71616u, 101696u, 94752u,
        124832u, 99392u, 122528u, 69312u, 92448u, 110944u, 115584u, 76256u
    };
    static constexpr uint32_t DST_VA[32] = {
        137984u, 138016u, 138112u, 138144u, 138240u, 138272u, 138368u, 138400u,
        138496u, 138528u, 138624u, 138656u, 138752u, 138784u, 138880u, 138912u,
        138048u, 138080u, 138176u, 138208u, 138304u, 138336u, 138432u, 138464u,
        138560u, 138592u, 138688u, 138720u, 138816u, 138848u, 138944u, 138976u
    };
};

}  // namespace ylm_v14
#endif  // __DAV_C220_VEC__
