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
namespace radial_opt {

struct Map64 {
    static constexpr uint32_t D0      = 0u;
    static constexpr uint32_t I0      = 1024u;
    static constexpr uint32_t R0      = 2048u;
    static constexpr uint32_t M_D     = 2560u;
    static constexpr uint32_t M_VALID = 2560u;
    static constexpr uint32_t M_I     = 2592u;
    static constexpr uint32_t M_LIM   = 2624u;
    static constexpr uint32_t CMP0    = 2816u;
    static constexpr uint32_t C_ONE16 = 3072u;
    static constexpr uint32_t ZERO_B  = 3328u;
    static constexpr uint32_t PACK_M  = 3584u;
    static constexpr uint32_t STEP    = 1024u;
    static constexpr uint32_t F0      = 4096u;
    static constexpr uint32_t F1      = F0 + 1u * STEP;
    static constexpr uint32_t F2      = F0 + 2u * STEP;
    static constexpr uint32_t F3      = F0 + 3u * STEP;
    static constexpr uint32_t F8      = 4352u;
    static constexpr uint32_t E4      = 12288u;
    static constexpr uint32_t O0      = 12544u;
    static constexpr uint32_t O1      = 13568u;
    static constexpr uint32_t O2      = 14592u;
    static constexpr uint32_t O3      = 15616u;
    static constexpr uint32_t O4      = 16640u;
    static constexpr uint32_t O5      = 17664u;
    static constexpr uint32_t TMP_TR  = 20480u;
    static constexpr uint32_t OUT0    = 24576u;
};

struct Map512 {
    static constexpr uint32_t D0       = 0u;
    static constexpr uint32_t I0       = 2048u;
    static constexpr uint32_t D1       = 4096u;
    static constexpr uint32_t I1       = 6144u;
    static constexpr uint32_t STEP     = 2048u;
    static constexpr uint32_t F0       = 8192u;
    static constexpr uint32_t F1       = F0 + 1u * STEP;
    static constexpr uint32_t F2       = F0 + 2u * STEP;
    static constexpr uint32_t F3       = F0 + 3u * STEP;
    static constexpr uint32_t F8       = 24832u;
    static constexpr uint32_t E4       = 41984u;
    static constexpr uint32_t M_VALID0 = 44032u;
    static constexpr uint32_t M_VALID1 = 44288u;
    static constexpr uint32_t M_D      = 44544u;
    static constexpr uint32_t M_I      = 44800u;
    static constexpr uint32_t CMP0     = 45056u;
    static constexpr uint32_t CMP1     = 45312u;
    static constexpr uint32_t C_ONE16  = 45568u;
    static constexpr uint32_t ZERO_B   = 45824u;
    static constexpr uint32_t M_ALL1_0 = 46080u;
    static constexpr uint32_t M_ALL0_0 = 46112u;
    static constexpr uint32_t M_ALL1_1 = 46144u;
    static constexpr uint32_t M_ALL0_1 = 46176u;
    static constexpr uint32_t PACK_M   = 46336u;
    static constexpr uint32_t R0       = 48128u;
    static constexpr uint32_t R1       = 50176u;
    static constexpr uint32_t O0       = 64768u;
    static constexpr uint32_t O1       = 66816u;
    static constexpr uint32_t O2       = 68864u;
    static constexpr uint32_t O3       = 70912u;
    static constexpr uint32_t O4       = 72960u;
    static constexpr uint32_t O5       = 75008u;
    static constexpr uint32_t TMP_TR   = 81920u;
    static constexpr uint32_t OUT0     = 130048u;
    static constexpr uint32_t OUT1     = 162816u;
};

struct Map512Stag32 {
    static constexpr uint32_t D0       = 0u;
    static constexpr uint32_t I0       = 2048u;
    static constexpr uint32_t R0       = 4096u;
    static constexpr uint32_t STEP     = 2080u;
    static constexpr uint32_t F0       = 8192u;
    static constexpr uint32_t F8       = 25344u;
    static constexpr uint32_t SE0      = 10240u;
    static constexpr uint32_t SE1      = 12288u;
    static constexpr uint32_t SE2      = 14336u;
    static constexpr uint32_t E4       = 41984u;
    static constexpr uint32_t O0       = 44288u;
    static constexpr uint32_t O1       = 46336u;
    static constexpr uint32_t O2       = 48384u;
    static constexpr uint32_t O3       = 50432u;
    static constexpr uint32_t O4       = 52480u;
    static constexpr uint32_t O5       = 54528u;
    static constexpr uint32_t M_D      = 57344u;
    static constexpr uint32_t M_I      = 57600u;
    static constexpr uint32_t M_VALID0 = 57856u;
    static constexpr uint32_t CMP0     = 58112u;
    static constexpr uint32_t ZERO_B   = 58624u;
    static constexpr uint32_t OUT0     = 65536u;
};

struct Map1536Nb8 {
    static constexpr uint32_t D0       = 0u;
    static constexpr uint32_t I0       = 6144u;
    static constexpr uint32_t D1       = 12288u;
    static constexpr uint32_t I1       = 18432u;
    static constexpr uint32_t F0       = 24576u;
    static constexpr uint32_t F1       = 30784u;
    static constexpr uint32_t F2       = 36992u;
    static constexpr uint32_t F3       = 43200u;
    static constexpr uint32_t F4       = 49408u;
    static constexpr uint32_t F5       = 55616u;
    static constexpr uint32_t F6       = 61824u;
    static constexpr uint32_t F7       = 68032u;
    static constexpr uint32_t SE0      = 30720u;
    static constexpr uint32_t SE1      = 36864u;
    static constexpr uint32_t SO4      = 43264u;
    static constexpr uint32_t SO0      = 49408u;
    static constexpr uint32_t SO1      = 55552u;
    static constexpr uint32_t SO2      = 61696u;
    static constexpr uint32_t SO3      = 67840u;
    static constexpr uint32_t E4       = 75776u;
    static constexpr uint32_t O0       = 82176u;
    static constexpr uint32_t O1       = 88320u;
    static constexpr uint32_t M_VALID0 = 94464u;
    static constexpr uint32_t M_VALID1 = 94720u;
    static constexpr uint32_t M_D      = 94976u;
    static constexpr uint32_t M_I      = 95232u;
    static constexpr uint32_t CMP0     = 95488u;
    static constexpr uint32_t CMP1     = 95744u;
    static constexpr uint32_t M_ALL1_0 = 96000u;
    static constexpr uint32_t M_ALL0_0 = 96032u;
    static constexpr uint32_t M_ALL1_1 = 96064u;
    static constexpr uint32_t M_ALL0_1 = 96096u;
    static constexpr uint32_t ZERO_B   = 96512u;
    static constexpr uint32_t OUT0     = 96768u;
    static constexpr uint32_t OUT1     = 145920u;
};

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__
