/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_COPY_H
#define QIJI_PE_COPY_H

#include "kunit_pe_mask.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void PeRunCopyTiny(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint64_t desc)
{
    if (get_block_idx() != 0) {
        return;
    }
    uint16_t blks = static_cast<uint16_t>(desc & 0xFFFFULL);
    int32_t nm = static_cast<int32_t>((desc >> 16) & 0xFFFFULL);
    copy_gm_to_ubuf(
        PeUbPtr<uint32_t>(0u), reinterpret_cast<__gm__ const uint32_t *>(x), 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    PeEmitMaskScalar(reinterpret_cast<__gm__ uint8_t *>(padMask), 8192u, nm, 0x0101010101010101ULL);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ uint32_t *>(z), PeUbPtr<uint32_t>(0u), 0, 1, blks, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void PeRunPadTiny(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint64_t desc)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t useLast = static_cast<int32_t>(desc & 1ULL);
    int32_t seqL = static_cast<int32_t>((desc >> 4) & 0xFFFFULL);
    int32_t patchD = static_cast<int32_t>((desc >> 20) & 0xFFFFULL);
    __ubuf__ uint32_t *buf = PeUbPtr<uint32_t>(0u);
    copy_gm_to_ubuf_align_b32(
        buf, reinterpret_cast<__gm__ const uint32_t *>(x),
        0, 1, static_cast<uint32_t>(seqL) << 2, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    *PeUbPtr<uint64_t>(512u) = 0ULL;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b8(
        reinterpret_cast<__gm__ uint8_t *>(padMask), PeUbPtr<uint8_t>(512u), 0, 1, 1, 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t fv = (useLast != 0) ? buf[seqL - 1] : 0u;
    for (int32_t k = seqL; k < patchD; ++k) {
        buf[k] = fv;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    PeStoreU32(reinterpret_cast<__gm__ uint32_t *>(z), buf, patchD);
}

__aicore__ __attribute__((always_inline)) inline void PeRunCopyQuad4(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint64_t desc)
{
    int32_t wid = static_cast<int32_t>(get_block_idx());
    if (wid >= 4) {
        return;
    }
    int32_t base = static_cast<int32_t>((desc >> 8) & 0xFFFFULL);
    int32_t rem = static_cast<int32_t>((desc >> 24) & 0xFFULL);
    int32_t nm = static_cast<int32_t>((desc >> 32) & 0xFFFFULL);
    int32_t blo = wid * base + ((wid < rem) ? wid : rem);
    int32_t bl = base + ((wid < rem) ? 1 : 0);
    __gm__ const uint32_t *xg = reinterpret_cast<__gm__ const uint32_t *>(x);
    __gm__ uint32_t *zg = reinterpret_cast<__gm__ uint32_t *>(z);
    uint16_t q = static_cast<uint16_t>(bl >> 2);
    uint16_t b3 = static_cast<uint16_t>(bl - (static_cast<int32_t>(q) * 3));
    int64_t dq = static_cast<int64_t>(q) << 3;
    int64_t w0 = static_cast<int64_t>(blo) << 3;
    copy_gm_to_ubuf(PeUbPtr<uint32_t>(0u), xg + w0, 0, 1, q, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(PeUbPtr<uint32_t>(8256u), xg + w0 + dq, 0, 1, q, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_gm_to_ubuf(PeUbPtr<uint32_t>(16512u), xg + w0 + dq * 2, 0, 1, q, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_gm_to_ubuf(PeUbPtr<uint32_t>(24768u), xg + w0 + dq * 3, 0, 1, b3, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    if (wid == 3) {
        PeEmitMaskScalar(reinterpret_cast<__gm__ uint8_t *>(padMask), 41280u, nm, 0x0101010101010101ULL);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(zg + w0, PeUbPtr<uint32_t>(0u), 0, 1, q, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(zg + w0 + dq, PeUbPtr<uint32_t>(8256u), 0, 1, q, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(zg + w0 + dq * 2, PeUbPtr<uint32_t>(16512u), 0, 1, q, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(zg + w0 + dq * 3, PeUbPtr<uint32_t>(24768u), 0, 1, b3, 0, 0);
}

#endif

}

#endif
