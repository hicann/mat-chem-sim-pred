/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsTinyFast {

struct DfPair {
    float hi;
    float lo;
};

static __aicore__ inline DfPair DfSplit(float a)
{
    const float c = 4097.0f * a;
    const float hi = c - (c - a);
    return {hi, a - hi};
}

static __aicore__ inline float AbsF32(float x)
{
    return __builtin_fabsf(x);
}

template <typename T>
static __aicore__ inline __ubuf__ T* UbAt(uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(off));
}

constexpr uint32_t OFF_OUTDIST   =      0U;
constexpr uint32_t OFF_OUTIDX    =   8192U;
constexpr uint32_t OFF_SEQSMALL  =  16384U;
constexpr uint32_t OFF_OUTNUM    =  18464U;
constexpr uint32_t OFF_BOXMETA   =  18720U;
constexpr uint32_t OFF_POSCHUNK  =  19008U;
constexpr uint32_t OFF_POSOFF    =  19264U;
constexpr uint32_t OFF_NOSELF    =  19520U;
constexpr uint32_t OFF_NEGD2     =  20736U;
constexpr uint32_t OFF_QI        =  23296U;
constexpr uint32_t OFF_ROWIDX    =  23936U;
constexpr uint32_t OFF_PROPA     =  24576U;
constexpr uint32_t OFF_DHI       =  27648U;
constexpr uint32_t OFF_SORTEDI   =  30208U;
constexpr uint32_t OFF_DLO       =  31232U;
constexpr uint32_t OFF_JLO       =  34816U;
constexpr uint32_t OFF_XYZ       =  38400U;
constexpr uint32_t OFF_D32       =  38912U;
constexpr uint32_t OFF_MASK      =  40960U;
constexpr uint32_t OFF_MASKEDIDX =  41472U;
constexpr uint32_t OFF_CONST     =  42496U;
constexpr uint32_t OFF_NEGIDX    =  44800U;
constexpr uint32_t OFF_ZERO      =  49152U;
constexpr uint32_t OFF_DIAGINF   =  50432U;

template <bool kSingleBatch>
static __aicore__ inline void PrewarmBatchL2(GM_ADDR pos, GM_ADDR box, uint32_t packedNK)
{
#if defined(__DAV_C220_CUBE__)
    const uint32_t N = packedNK >> 16U;
    if constexpr (kSingleBatch) {
        const uint16_t posBlks = static_cast<uint16_t>((N * 3U) >> 3U);
        if (posBlks > 0U && ((reinterpret_cast<uintptr_t>(pos) & 31U) == 0U)) {
            copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(512U), reinterpret_cast<__gm__ uint32_t*>(pos),
                            0, 1U, posBlks, 0U, 0U, PAD_NONE);
        }
        if ((reinterpret_cast<uintptr_t>(box) & 31U) == 0U) {
            copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U), reinterpret_cast<__gm__ uint32_t*>(box),
                            0, 1U, 1U, 0U, 0U, PAD_NONE);
        }
    } else {
        const uint32_t bCur = static_cast<uint32_t>(get_block_idx());
        if ((reinterpret_cast<uintptr_t>(pos) & 31U) == 0U) {
            const uint32_t ps = (bCur * N * 3U) >> 3U;
            const uint32_t pe = ((bCur + 1U) * N * 3U) >> 3U;
            if (pe > ps) {
                copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(512U),
                                reinterpret_cast<__gm__ uint32_t*>(pos) + (ps << 3U),
                                0, 1U, static_cast<uint16_t>(pe - ps), 0U, 0U, PAD_NONE);
            }
        }
        if ((reinterpret_cast<uintptr_t>(box) & 31U) == 0U && (bCur == 0U || bCur == 1U)) {
            copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U),
                            reinterpret_cast<__gm__ uint32_t*>(box) + ((bCur == 1U) ? 8U : 0U),
                            0, 1U, 1U, 0U, 0U, PAD_NONE);
        }
    }
#else
    (void)pos; (void)box; (void)packedNK;
#endif
}

static __aicore__ inline bool ComputeBoxInvToMeta(__ubuf__ const float* pBoxSrc, __ubuf__ float* pInvDst)
{
    return NsNeighborListPbc::NsMicro::ComputeBoxInvToMeta(pBoxSrc, pInvDst);
}

} // namespace NsTinyFast
