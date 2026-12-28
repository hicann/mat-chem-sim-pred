/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_COMMON_H
#define QIJI_SW_COMMON_H

#include <cstdint>
#include "kernel_operator.h"

namespace qiji_sw_dev {

enum SwDevRoute : int32_t {
    SW_DEV_ROUTE_NOOP = 0,
    SW_DEV_ROUTE_MIX_CPY = 1,
    SW_DEV_ROUTE_MIX_G2D_W4 = 2,
    SW_DEV_ROUTE_MIX_G1D = 3,
    SW_DEV_ROUTE_MIX_SP8 = 4,
    SW_DEV_ROUTE_CONTIG_2STG = 5,
    SW_DEV_ROUTE_HOV32K_3S = 6,
    SW_DEV_ROUTE_MED64_4C = 7,
    SW_DEV_ROUTE_OV4X_DBUF8 = 8,
    SW_DEV_ROUTE_FB_F32 = 9,
    SW_DEV_ROUTE_FB_F16 = 10
};

#ifdef __DAV_C220_VEC__

__aicore__ inline int64_t SwLinearAivIdx()
{
    return static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
}

__aicore__ inline event_t SwEventBySlot(int32_t slot)
{
    if (slot == 0) {
        return EVENT_ID0;
    }
    return (slot == 1) ? EVENT_ID1 : EVENT_ID2;
}

__aicore__ inline void SwFillIota64(__ubuf__ int32_t* dst, int32_t baseVal)
{
    __ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(dst);
    uint64_t cur = static_cast<uint64_t>(static_cast<uint32_t>(baseVal))
        | (static_cast<uint64_t>(static_cast<uint32_t>(baseVal + 1)) << 32);
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        dst64[i] = cur;
        cur += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t off16 = 16;
    int32_t off32 = 32;
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(dst + 16, dst, off16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(dst + 32, dst, off32, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void SwFillIotaM64(__ubuf__ int32_t* dst, int32_t baseVal, int32_t cnt)
{
    SwFillIota64(dst, baseVal);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    int32_t built = 64;
    while (built < cnt) {
        const int32_t left = cnt - built;
        const int32_t take = (left < built) ? left : built;
        int32_t delta = built;
        vadds(dst + built, dst, delta, static_cast<uint8_t>((take + 63) >> 6), 1, 1, 8, 8);
        built += take;
        if (built < cnt) {
            pipe_barrier(PIPE_V);
        }
    }
}

#endif

}

#endif
