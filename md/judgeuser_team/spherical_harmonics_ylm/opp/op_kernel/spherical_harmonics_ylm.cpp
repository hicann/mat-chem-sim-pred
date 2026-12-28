/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define YLM_OPP_BUILD
#include "spherical_harmonics_ylm_kernel.h"

extern "C" __global__ __aicore__ void spherical_harmonics_ylm(
    GM_ADDR direction, GM_ADDR ylm, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(td, tiling);
    if (td.lmax == 0U) {
        uint32_t dirBegin = 0U;
        uint32_t dirEnd = 0U;
        if (!NsSphericalHarmonicsYlm::SplitDirsFast(td.totalDirs, td.baseB8, td.remB8, dirBegin, dirEnd)) {
            return;
        }
        constexpr NsSphericalHarmonicsYlm::DynamicYlmCoeffs cf =
            NsSphericalHarmonicsYlm::DynCoeffsHolder<0U>::val;
        constexpr uint32_t kTile = 4096U;
        NsSphericalHarmonicsYlm::DupR(0U, cf.sp[0][0][0], static_cast<uint8_t>(kTile >> 6U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t pos = dirBegin; pos < dirEnd; pos += kTile) {
            const uint32_t cur = ((dirEnd - pos) < kTile) ? (dirEnd - pos) : kTile;
            NsSphericalHarmonicsYlm::RawStoreF32(ylm, static_cast<uint64_t>(pos), 0U, cur);
        }
    } else if (td.lmax == 1U) {
        NsSphericalHarmonicsYlm::EvalVecL12Compact(direction, ylm, td.totalDirs, td.baseB8, td.remB8, 0U);
    } else if (td.lmax == 2U) {
        NsSphericalHarmonicsYlm::EvalVecL12Compact(direction, ylm, td.totalDirs, td.baseB8, td.remB8, 1U);
    } else if (td.lmax == 3U) {
        NsSphericalHarmonicsYlm::EvalVecL3(direction, ylm, td.totalDirs, td.baseB8, td.remB8);
    } else if (td.lmax == 4U) {
        NsSphericalHarmonicsYlm::EvalVecL4(direction, ylm, td.totalDirs, td.baseB8, td.remB8);
    }
}
