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

#include "patch_embed_overlap_common.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dTinyA32Mdcci(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t blks) {
    copy_gm_to_ubuf(PeoUb<uint8_t, 0u>(), x, 0, 1, static_cast<uint16_t>(blks), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    auto* m64 = reinterpret_cast<__gm__ volatile uint64_t*>(mask);
    uint64_t w = 0x0101010101010101ULL;
    m64[0] = w; m64[1] = w; m64[2] = w; m64[3] = w;
    m64[4] = w; m64[5] = w; m64[6] = w; m64[7] = w;
    DcciLine(mask);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(z, PeoUb<uint8_t, 0u>(), 0, 1, static_cast<uint16_t>(blks), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dTinyA32(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint32_t blks, uint32_t total_mask) {
    constexpr uint32_t UB_MASK = 16384u;
    copy_gm_to_ubuf(PeoUb<uint8_t, 0u>(), x, 0, 1, static_cast<uint16_t>(blks), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    uint64_t w = 0x0101010101010101ULL;
    __ubuf__ uint64_t* m64 = PeoUb<uint64_t, UB_MASK>();
    m64[0] = w;
    if (total_mask > 8u) {
        m64[1] = w; m64[2] = w; m64[3] = w;
        m64[4] = w; m64[5] = w; m64[6] = w; m64[7] = w;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(mask, PeoUb<uint8_t, UB_MASK>(), 0, 1, total_mask, 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(z, PeoUb<uint8_t, 0u>(), 0, 1, static_cast<uint16_t>(blks), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dTinyGen(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t total_z_bytes = static_cast<uint32_t>(cfg & 0xFFFFULL);
    uint32_t total_mask = static_cast<uint32_t>((cfg >> 16) & 0xFFFFULL);
    constexpr uint32_t UB_MASK = 8448u;
    CopyGmToUbB32(PeoUb<uint8_t, 0u>(), x, total_z_bytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (total_mask <= 64u) {
        PeoFillMaskScalar64<UB_MASK, EVENT_ID4>(0x0101010101010101ULL);
    } else {
        PeoFillMaskVec<UB_MASK, EVENT_ID4>(total_mask, 0x01010101);
    }
    CopyUbToGmB8(mask, PeoUb<uint8_t, UB_MASK>(), total_mask);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z, PeoUb<uint8_t, 0u>(), total_z_bytes);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_MASK, bool MASK_LE_64, uint32_t A32_BIT>
static __aicore__ __attribute__((always_inline)) inline void PeoCopy1dFastEmitMask(
    GM_ADDR mask, uint32_t total_mask, uint64_t cfg) {
    if constexpr (MASK_LE_64) {
        PeoFillMaskScalar64<UB_MASK, EVENT_ID1>(0x0101010101010101ULL);
    } else {
        if (total_mask <= 64u) {
            PeoFillMaskScalar64<UB_MASK, EVENT_ID1>(0x0101010101010101ULL);
        } else {
            PeoFillMaskVec<UB_MASK, EVENT_ID1>(total_mask, 0x01010101);
        }
    }
    if ((cfg & (1ULL << A32_BIT)) != 0ULL) {
        copy_ubuf_to_gm(mask, PeoUb<uint8_t, UB_MASK>(), 0, 1, static_cast<uint16_t>(total_mask >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(mask, PeoUb<uint8_t, UB_MASK>(), 0, 1, total_mask, 0, 0, 0, 0);
    }
}

template <bool MASK_LE_64, uint32_t A32_BIT, bool TRAILING_BARRIER>
static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dFastA32Impl(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask, uint64_t cfg) {
    uint32_t z_base = static_cast<uint32_t>(cfg & 0xFFFFULL);
    uint32_t z_rem = static_cast<uint32_t>((cfg >> 16) & 0xFFULL);
    uint32_t total_mask = MASK_LE_64 ? static_cast<uint32_t>((cfg >> 24) & 0xFFULL)
                                     : static_cast<uint32_t>((cfg >> 24) & 0xFFFFULL);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t c_start = 0u;
    uint32_t c_cnt = 0u;
    PeoCoreSliceU32(cid, z_base, z_rem, c_start, c_cnt);
    uint64_t off = static_cast<uint64_t>(c_start) << 9;
    uint16_t blks16 = static_cast<uint16_t>(c_cnt << 4);
    copy_gm_to_ubuf(PeoUb<uint8_t, 0u>(), x + off, 0, 1, blks16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (cid == 0u) {
        PeoCopy1dFastEmitMask<164864u, MASK_LE_64, A32_BIT>(mask, total_mask, cfg);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(z + off, PeoUb<uint8_t, 0u>(), 0, 1, blks16, 0, 0);
    if constexpr (TRAILING_BARRIER) {
        pipe_barrier(PIPE_MTE3);
    }
}

template <uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline bool PeoCopy1dCoreByteRange(
    GM_ADDR mask, uint64_t total_z_bytes, uint64_t total_mask, uint32_t cid,
    uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem,
    uint64_t& b_start, uint64_t& my_bytes) {
    uint64_t c_start = 0ULL;
    uint64_t c_cnt = 0ULL;
    PeoCoreSliceU64(cid, z_base, z_rem, c_start, c_cnt);
    if (c_cnt == 0ULL) {
        WritePadMaskFast<UB_MASK, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
        pipe_barrier(PIPE_MTE3);
        return false;
    }
    b_start = c_start << 9;
    uint64_t b_end = (c_start + c_cnt) << 9;
    if (b_end > total_z_bytes) {
        b_end = total_z_bytes;
    }
    my_bytes = b_end - b_start;
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dMed(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint64_t total_z_bytes, uint64_t total_mask,
    uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    constexpr uint32_t UB_BUF0 = 0u;
    constexpr uint32_t UB_MASK = 164864u;
    uint64_t b_start = 0ULL;
    uint64_t my_bytes64 = 0ULL;
    if (!PeoCopy1dCoreByteRange<UB_MASK>(mask, total_z_bytes, total_mask, cid,
                                         z_base, z_rem, m_base, m_rem, b_start, my_bytes64)) {
        return;
    }
    uint32_t my_bytes = static_cast<uint32_t>(my_bytes64);
    CopyGmToUbB32(PeoUb<uint8_t, UB_BUF0>(), x + b_start, my_bytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    WritePadMaskFast<UB_MASK, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    CopyUbToGmB32(z + b_start, PeoUb<uint8_t, UB_BUF0>(), my_bytes);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_CUR, uint32_t UB_NXT, uint32_t TILE_B, event_t EV_CUR, event_t EV_NXT>
static __aicore__ __attribute__((always_inline)) inline void PeoCopy1dLargeSlotStep(
    __gm__ const uint8_t* src, __gm__ uint8_t* dst, uint32_t cur, uint64_t rem_nxt) {
    if (rem_nxt > 0ULL) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_NXT);
        uint32_t nxt = (rem_nxt > TILE_B) ? TILE_B : static_cast<uint32_t>(rem_nxt);
        CopyGmToUbB32(PeoUb<uint8_t, UB_NXT>(), src, nxt);
        set_flag(PIPE_MTE2, PIPE_MTE3, EV_NXT);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EV_CUR);
    CopyUbToGmB32(dst, PeoUb<uint8_t, UB_CUR>(), cur);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_CUR);
}

static __aicore__ __attribute__((always_inline)) inline void PeoRunCopy1dLarge(
    GM_ADDR x, GM_ADDR z, GM_ADDR mask,
    uint64_t total_z_bytes, uint64_t total_mask,
    uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem) {
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    constexpr uint32_t TILE_B = 81920u;
    constexpr uint32_t UB_BUF0 = 0u;
    constexpr uint32_t UB_BUF1 = 86016u;
    constexpr uint32_t UB_MASK = 172032u;
    uint64_t b_start = 0ULL;
    uint64_t rem = 0ULL;
    if (!PeoCopy1dCoreByteRange<UB_MASK>(mask, total_z_bytes, total_mask, cid,
                                         z_base, z_rem, m_base, m_rem, b_start, rem)) {
        return;
    }
    __gm__ const uint8_t* src = x + b_start;
    __gm__ uint8_t* dst = z + b_start;
    uint32_t cur0 = (rem > TILE_B) ? TILE_B : static_cast<uint32_t>(rem);
    CopyGmToUbB32(PeoUb<uint8_t, UB_BUF0>(), src, cur0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    WritePadMaskFast<UB_MASK, 16384u>(mask, total_mask, 0x01010101, cid, m_base, m_rem);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    uint32_t slot = 0u;
    while (rem > 0ULL) {
        uint32_t cur = (rem > TILE_B) ? TILE_B : static_cast<uint32_t>(rem);
        uint64_t rem_nxt = rem - cur;
        src += cur;
        if (slot == 0u) {
            PeoCopy1dLargeSlotStep<UB_BUF0, UB_BUF1, TILE_B, EVENT_ID0, EVENT_ID1>(src, dst, cur, rem_nxt);
        } else {
            PeoCopy1dLargeSlotStep<UB_BUF1, UB_BUF0, TILE_B, EVENT_ID1, EVENT_ID0>(src, dst, cur, rem_nxt);
        }
        dst += cur;
        rem = rem_nxt;
        slot ^= 1u;
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
