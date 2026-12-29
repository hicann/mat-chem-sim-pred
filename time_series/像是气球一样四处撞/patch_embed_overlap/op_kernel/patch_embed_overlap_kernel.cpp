/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "kernel_operator.h"

namespace peo_impl
{

using namespace AscendC;

enum PathId : uint32_t
{
    kSmallFlat = 0U,
    kMidFlat = 1U,
    kFlatStream = 2U,
    kPadSmall = 3U,
    kTinyOverlap = 4U,
    kUnitStrideD8 = 5U,
    kSmallStride4D6 = 6U,
    kHalfOverlap16S8 = 7U,
    kWideOverlap32S16 = 8U,
    kVredD8S3 = 9U,
};

struct KernelTiling
{
    uint32_t rows, length, patchLen, stride;
    uint32_t patches, padMode, pathKey, blockDim;
    uint32_t param0, param1, param2, param3;
    uint32_t param4, param5, param6, reserved;
};

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.rows = raw->rows;
    plan.length = raw->length;
    plan.patchLen = raw->patchLen;
    plan.stride = raw->stride;
    plan.patches = raw->patches;
    plan.padMode = raw->padMode;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.param0 = raw->param0;
    plan.param1 = raw->param1;
    plan.param2 = raw->param2;
    plan.param3 = raw->param3;
    plan.param4 = raw->param4;
    plan.param5 = raw->param5;
    plan.param6 = raw->param6;
    plan.reserved = raw->reserved;
    return plan;
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline uint32_t CeilDiv(uint32_t n, uint32_t d)
{
    if (d == 0U)
    {
        return 0U;
    }
    return (n + d - 1U) / d;
}

__aicore__ constexpr uint16_t EncHalf(uint32_t bytes)
{
    if (bytes == 0U)
    {
        return 0U;
    }
    uint32_t exp = 0U;
    for (uint32_t m = bytes; m > 1U; m >>= 1)
    {
        ++exp;
    }
    return static_cast<uint16_t>(((exp + 15U) << 10) | ((bytes - (1U << exp)) << (10U - exp)));
}

__aicore__ constexpr uint64_t Pat9Lo()
{
    uint64_t v = 0ULL;
    for (uint32_t j = 0U; j < 8U; ++j)
    {
        const uint32_t pos = j * 9U;
        if (pos < 64U)
        {
            v |= (0xFFULL << pos);
        }
    }
    return v;
}

__aicore__ constexpr uint64_t Pat9Hi()
{
    uint64_t v = 0ULL;
    for (uint32_t j = 0U; j < 14U; ++j)
    {
        const uint32_t pos = j * 9U;
        if (pos < 64U && pos + 8U > 64U)
        {
            v |= (0xFFULL >> (64U - pos));
        }
        else if (pos >= 64U && pos < 128U)
        {
            v |= (0xFFULL << (pos - 64U));
        }
    }
    return v;
}

__aicore__ inline void Mask128Below(uint64_t& lo, uint64_t& hi, uint32_t nBits)
{
    if (nBits >= 128U)
    {
        return;
    }
    if (nBits >= 64U)
    {
        hi &= (nBits == 64U) ? 0ULL : ((1ULL << (nBits - 64U)) - 1ULL);
        return;
    }
    lo &= (nBits == 0U) ? 0ULL : ((1ULL << nBits) - 1ULL);
    hi = 0ULL;
}

__aicore__ inline uint32_t WideRowOf(uint32_t w, uint32_t patches, uint32_t recipP)
{
    uint32_t r = static_cast<uint32_t>((static_cast<uint64_t>(w) * recipP) >> 32);
    if (w - r * patches >= patches)
    {
        ++r;
    }
    return r;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void EmitMaskOff(__gm__ uint8_t* base, uint32_t off, __ubuf__ uint8_t* src, uint32_t n)
{
    if (((off | n) & 31U) == 0U)
    {
        copy_ubuf_to_gm(base + off, src, 0, 1, static_cast<uint16_t>(n >> 5), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b8(base + off, src, 0, 1, n, 0, 0, 0, 0);
    }
}

__aicore__ inline void StoreWordsOff(__gm__ uint32_t* dst, uint32_t offW, __ubuf__ uint32_t* src, uint32_t cntW)
{
    if (((offW | cntW) & 7U) == 0U)
    {
        copy_ubuf_to_gm(dst + offW, src, 0, 1, static_cast<uint16_t>(cntW >> 3), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(dst + offW, src, 0, 1, cntW * 4U, 0, 0, 0, 0);
    }
}

__aicore__ inline void LoadWordsFast(__ubuf__ uint32_t* dst, __gm__ uint32_t* src, uint32_t startW, uint32_t cntW)
{
    if (((startW | cntW) & 7U) == 0U)
    {
        copy_gm_to_ubuf(dst, src + startW, 0, 1, static_cast<uint16_t>(cntW >> 3), 0, 0);
    }
    else
    {
        copy_gm_to_ubuf_align_b32(dst, src + startW, 0, 1, cntW * 4U, 0, 0, 0, 0);
    }
}

__aicore__ inline void FillSmallMaskAndEmit(GM_ADDR mask, uint32_t ubByteOff, uint32_t masks, bool zeroVal, TEventID ev)
{
    if (masks <= 64U)
    {
        const uint64_t v64 = zeroVal ? 0ULL : 0x0101010101010101ULL;
        __ubuf__ uint64_t* m64 = reinterpret_cast<__ubuf__ uint64_t*>(ubByteOff);
        const uint32_t words64 = CeilDiv(masks, 8U);
        for (uint32_t i = 0U; i < words64; ++i)
        {
            m64[i] = v64;
        }
        set_flag(PIPE_S, PIPE_MTE3, ev);
        wait_flag(PIPE_S, PIPE_MTE3, ev);
    }
    else
    {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(ubByteOff), zeroVal ? uint16_t{0} : uint16_t{0x0101}, 1, 1, 1,
                   8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
    }
    EmitMaskOff(reinterpret_cast<__gm__ uint8_t*>(mask), 0U, reinterpret_cast<__ubuf__ uint8_t*>(ubByteOff), masks);
}

__aicore__ inline void RawStoreMaskVal(__ubuf__ uint16_t* mUb, uint32_t bufBytes, GM_ADDR mask, uint32_t mStart,
                                       uint32_t mEnd, uint16_t val)
{
    if (mStart >= mEnd)
    {
        return;
    }
    const uint32_t fillB = MinU32(mEnd - mStart, bufBytes);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(mUb, val, static_cast<uint8_t>(CeilDiv(fillB, 256U)), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    for (uint32_t pos = mStart; pos < mEnd; pos += bufBytes)
    {
        const uint32_t ck = MinU32(bufBytes, mEnd - pos);
        EmitMaskOff(reinterpret_cast<__gm__ uint8_t*>(mask), pos, reinterpret_cast<__ubuf__ uint8_t*>(mUb), ck);
    }
}

__aicore__ inline void EmitSh36Ptr(__ubuf__ uint64_t*& d0, uint64_t& prev, uint64_t v)
{
    d0[0] = v;
    d0[32] = (v << 3) | (prev >> 61);
    d0[64] = (v << 6) | (prev >> 58);
    prev = v;
    ++d0;
}

__aicore__ inline void Pack3MasksZeroSpill(uint32_t kM0, uint32_t numRows, uint32_t length, uint32_t pc0)
{
    constexpr uint64_t kLo = Pat9Lo();
    constexpr uint64_t kHi = Pat9Hi();
    uint64_t l0 = kLo;
    uint64_t h0 = kHi;
    Mask128Below(l0, h0, (pc0 - 1U) * 9U + 8U);
    __ubuf__ uint64_t* d0 = reinterpret_cast<__ubuf__ uint64_t*>(kM0);
    uint64_t prev = 0ULL;
    const uint32_t rem = length - 64U;
    EmitSh36Ptr(d0, prev, l0);
    uint64_t cur = h0;
    uint32_t bit = rem;
    for (uint32_t r = 1U; r < numRows; ++r)
    {
        if (bit == 0U)
        {
            EmitSh36Ptr(d0, prev, l0);
            cur = h0;
            bit = rem;
            continue;
        }
        const uint32_t rsh = 64U - bit;
        EmitSh36Ptr(d0, prev, cur | (l0 << bit));
        const uint64_t mid = (l0 >> rsh) | (h0 << bit);
        const uint32_t nb = bit + rem;
        if (nb >= 64U)
        {
            EmitSh36Ptr(d0, prev, mid);
            cur = h0 >> rsh;
            bit = nb - 64U;
        }
        else
        {
            cur = mid;
            bit = nb;
        }
    }
    if (bit > 0U)
    {
        EmitSh36Ptr(d0, prev, cur);
    }
    EmitSh36Ptr(d0, prev, 0ULL);
}

__aicore__ inline void RunSmallFlat(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t blks = plan.param0;
    const uint32_t padL = plan.param1;
    const uint32_t masks = plan.param2;
    if (padL != 0U)
    {
        set_mov_pad_val(0ULL);
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0,
                                  static_cast<uint16_t>(blks), padL * 4U, 0, static_cast<uint8_t>(8U - padL), 0, 0);
    }
    else
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0, 1,
                        static_cast<uint16_t>(blks), 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    FillSmallMaskAndEmit(mask, 8192U, masks, padL != 0U, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), reinterpret_cast<__ubuf__ uint32_t*>(0), 0, 1,
                    static_cast<uint16_t>(blks), 0, 0);
}

__aicore__ inline void RunMidFlatSmall(__gm__ uint32_t* xP, __gm__ uint32_t* zP, GM_ADDR mask, uint32_t cid, uint32_t n,
                                       uint32_t totalM)
{
    const uint32_t c0 = n >> 1;
    const uint32_t c1 = n - c0;
    if (c0 > 0U)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(0), xP, 0, 1, static_cast<uint16_t>(c0), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    if (cid == 0U)
    {
        FillSmallMaskAndEmit(mask, 131072U, totalM, false, EVENT_ID7);
    }
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(32768U), xP + c0 * 8U, 0, 1, static_cast<uint16_t>(c1), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    if (c0 > 0U)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(zP, reinterpret_cast<__ubuf__ uint32_t*>(0), 0, 1, static_cast<uint16_t>(c0), 0, 0);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(zP + c0 * 8U, reinterpret_cast<__ubuf__ uint32_t*>(32768U), 0, 1, static_cast<uint16_t>(c1), 0, 0);
}

__aicore__ inline void RunMidFlat(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t cid = GetBlockIdx();
    const uint32_t totalBlks = plan.param0;
    const uint32_t bpc = plan.param1;
    const uint32_t totalM = plan.param2;
    const uint32_t b0 = cid * bpc;
    if (b0 >= totalBlks)
    {
        return;
    }
    const uint32_t n = MinU32(bpc, totalBlks - b0);
    __gm__ uint32_t* xP = reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(b0) * 8ULL;
    __gm__ uint32_t* zP = reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(b0) * 8ULL;
    if (n < 256U)
    {
        RunMidFlatSmall(xP, zP, mask, cid, n, totalM);
        return;
    }
    const uint32_t c0 = 64U;
    const uint32_t rem = n - c0;
    const uint32_t c1 = MinU32(192U, rem >> 1);
    const uint32_t c2 = (rem - c1) >> 1;
    const uint32_t c3 = rem - c1 - c2;
    const uint32_t cnts[4] = {c0, c1, c2, c3};
    const uint32_t offs[4] = {0U, c0, c0 + c1, c0 + c1 + c2};
    const TEventID evs[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    for (uint32_t s = 0U; s < 4U; ++s)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(s * 32768U), xP + offs[s] * 8U, 0, 1,
                        static_cast<uint16_t>(cnts[s]), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, evs[s]);
        if (s == 0U && cid == 0U)
        {
            FillSmallMaskAndEmit(mask, 131072U, totalM, false, EVENT_ID7);
        }
    }
    for (uint32_t s = 0U; s < 4U; ++s)
    {
        wait_flag(PIPE_MTE2, PIPE_MTE3, evs[s]);
        copy_ubuf_to_gm(zP + offs[s] * 8U, reinterpret_cast<__ubuf__ uint32_t*>(s * 32768U), 0, 1,
                        static_cast<uint16_t>(cnts[s]), 0, 0);
    }
}

__aicore__ inline void RunFlatStream(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t blks = plan.param0 >> 3;
    const uint32_t masks = plan.param1;
    const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(blks) * core) / cores);
    const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(blks) * (core + 1U)) / cores);
    const uint32_t mU = CeilDiv(masks, 32U);
    const uint32_t ms = static_cast<uint32_t>((static_cast<uint64_t>(mU) * core) / cores) * 32U;
    const uint32_t me = MinU32(masks, static_cast<uint32_t>((static_cast<uint64_t>(mU) * (core + 1U)) / cores) * 32U);
    constexpr uint32_t kStageBlks = 2048U;
    constexpr uint32_t kStageBytes = kStageBlks * 32U;
    uint32_t stage = 0U;
    for (uint32_t pos = b0; pos < b1; pos += kStageBlks, stage ^= 1U)
    {
        const uint32_t c = MinU32(kStageBlks, b1 - pos);
        const TEventID ev = (stage != 0U) ? EVENT_ID1 : EVENT_ID0;
        if (pos >= b0 + 2U * kStageBlks)
        {
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(stage * kStageBytes),
                        reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(pos) * 8ULL, 0, 1,
                        static_cast<uint16_t>(c), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(pos) * 8ULL,
                        reinterpret_cast<__ubuf__ uint32_t*>(stage * kStageBytes), 0, 1, static_cast<uint16_t>(c), 0,
                        0);
        if (pos + 2U * kStageBlks < b1)
        {
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
    }
    RawStoreMaskVal(reinterpret_cast<__ubuf__ uint16_t*>(131072U), 16384U, mask, ms, me, uint16_t{0x0101});
}

__aicore__ inline void EmitZeroMaskSingle(GM_ADDR mask)
{
    *reinterpret_cast<__ubuf__ uint64_t*>(4096U) = 0ULL;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(mask), reinterpret_cast<__ubuf__ uint8_t*>(4096U), 0, 1,
                             1, 0, 0, 0, 0);
}

__aicore__ inline void RunPadLastGather(GM_ADDR z, uint32_t len, uint32_t pl)
{
    __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(1024U);
    const uint32_t lastB = (len - 1U) * 4U;
    for (uint32_t d = 0U; d < pl; ++d)
    {
        idx[d] = (d < len) ? (d * 4U) : lastB;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, (pl == 64U) ? ~0ULL : ((1ULL << pl) - 1ULL));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(2048U), idx, 0, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreWordsOff(reinterpret_cast<__gm__ uint32_t*>(z), 0U, reinterpret_cast<__ubuf__ uint32_t*>(2048U), pl);
}

__aicore__ inline void RunPadSmall(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t len = plan.length;
    const uint32_t pl = plan.patchLen;
    if (plan.param0 == 0U)
    {
        set_mov_pad_val(0ULL);
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0, 1,
                                  len * 4U, 0, static_cast<uint8_t>(8U - len), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        EmitZeroMaskSingle(mask);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        StoreWordsOff(reinterpret_cast<__gm__ uint32_t*>(z), 0U, reinterpret_cast<__ubuf__ uint32_t*>(0), pl);
        return;
    }
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0, 1,
                              len * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EmitZeroMaskSingle(mask);
    if (plan.param0 != 1U)
    {
        RunPadLastGather(z, len, pl);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(64U), reinterpret_cast<__ubuf__ uint32_t*>(0), 1, 8, 1);
    __ubuf__ int32_t* outP = reinterpret_cast<__ubuf__ int32_t*>(64U + (len - 1U) * 32U);
    if (len > 1U)
    {
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << (len - 1U)) - 1ULL);
        vadds(outP, reinterpret_cast<__ubuf__ int32_t*>(0), 0, 1, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreWordsOff(reinterpret_cast<__gm__ uint32_t*>(z), 0U, reinterpret_cast<__ubuf__ uint32_t*>(outP), pl);
}

__aicore__ inline void RunTinyOverlap(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t rows = plan.rows;
    const uint32_t length = plan.length;
    const uint32_t patchLen = plan.patchLen;
    const uint32_t stride = plan.stride;
    const uint32_t patches = plan.patches;
    const uint32_t inW = rows * length;
    const uint32_t outW = rows * patches * patchLen;
    const uint32_t totalM = rows * patches;

    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0, 1,
                              inW * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    FillSmallMaskAndEmit(mask, 4096U, totalM, false, EVENT_ID1);

    __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(1024U);
    for (uint32_t r = 0U; r < rows; ++r)
    {
        const uint32_t rb = r * length * 4U;
        for (uint32_t p = 0U; p < patches; ++p)
        {
            const uint32_t pb = rb + p * stride * 4U;
            for (uint32_t d = 0U; d < patchLen; ++d)
            {
                *idx++ = pb + d * 4U;
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, (outW == 64U) ? ~0ULL : ((1ULL << outW) - 1ULL));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(2048U), reinterpret_cast<__ubuf__ uint32_t*>(1024U), 0, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreWordsOff(reinterpret_cast<__gm__ uint32_t*>(z), 0U, reinterpret_cast<__ubuf__ uint32_t*>(2048U), outW);
}

__aicore__ inline void BuildUnitStrideD8Index(uint32_t rows, uint32_t length, uint32_t patches, uint32_t rowW)
{
    __ubuf__ uint64_t* e64 = reinterpret_cast<__ubuf__ uint64_t*>(8192U);
    for (uint32_t g = 0U; g < 16U; ++g)
    {
        uint64_t v = 0ULL;
        for (uint32_t l = 0U; l < 4U; ++l)
        {
            const uint32_t it = g * 4U + l;
            v |= static_cast<uint64_t>(EncHalf(((it >> 3) + (it & 7U)) * 4U)) << (16U * l);
        }
        e64[g] = v;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    __ubuf__ int32_t* idx = reinterpret_cast<__ubuf__ int32_t*>(10240U);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162s32r(idx, reinterpret_cast<__ubuf__ half*>(8192U), 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    for (uint32_t pOff = 8U; pOff <= 24U; pOff += 8U)
    {
        if (patches > pOff)
        {
            vadds(idx + pOff * 8U, idx, static_cast<int32_t>(pOff * 4U), 1, 1, 1, 8, 8);
        }
    }
    if (patches > 8U)
    {
        pipe_barrier(PIPE_V);
    }
    if (patches > 32U)
    {
        vadds(idx + 256U, idx, 128, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_mask_count();
    for (uint32_t d = 1U; d < rows; d <<= 1)
    {
        set_vector_mask(0ULL, MinU32(d, rows - d) * rowW);
        vadds(idx + d * rowW, idx, static_cast<int32_t>(d * length * 4U), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void RunUnitStrideD8(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t masks = plan.rows * plan.patches;
    const uint32_t rowW = plan.patches * 8U;
    LoadWordsFast(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), 0U,
                  plan.rows * plan.length);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    FillSmallMaskAndEmit(mask, 32768U, masks, false, EVENT_ID3);
    BuildUnitStrideD8Index(plan.rows, plan.length, plan.patches, rowW);
    set_vector_mask(0ULL, plan.rows * rowW);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(20480U), reinterpret_cast<__ubuf__ uint32_t*>(10240U), 0, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), reinterpret_cast<__ubuf__ uint32_t*>(20480U), 0, 1,
                    static_cast<uint16_t>(masks), 0, 0);
    set_mask_norm();
}

__aicore__ inline void BuildStride4D6Index(uint32_t myRows, uint32_t length, uint32_t patches, uint32_t rowW)
{
    __ubuf__ uint64_t* e64 = reinterpret_cast<__ubuf__ uint64_t*>(8192U);
    for (uint32_t g = 0U; g < 12U; ++g)
    {
        uint64_t v = 0ULL;
        for (uint32_t l = 0U; l < 4U; ++l)
        {
            const uint32_t it = g * 4U + l;
            const uint32_t p = it / 6U;
            const uint32_t d = it - p * 6U;
            v |= static_cast<uint64_t>(EncHalf((p * 4U + d) * 4U)) << (16U * l);
        }
        e64[g] = v;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    __ubuf__ int32_t* idx = reinterpret_cast<__ubuf__ int32_t*>(10240U);
    set_mask_norm();
    set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
    vconv_f162s32r(idx, reinterpret_cast<__ubuf__ half*>(8192U), 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    if (patches > 8U)
    {
        set_vector_mask(0ULL, (1ULL << ((patches - 8U) * 6U)) - 1ULL);
        vadds(idx + 48U, idx, 128, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    const int32_t rs = static_cast<int32_t>(length * 4U);
    set_mask_count();
    for (uint32_t d = 1U; d < myRows; d <<= 1)
    {
        const uint32_t cnt = MinU32(d, myRows - d);
        set_vector_mask(0ULL, cnt * rowW);
        vadds(idx + d * rowW, idx, static_cast<int32_t>(d) * rs, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline bool ComputeStride4D6Slice(uint32_t core, uint32_t cores, uint32_t rows, uint32_t* rStart,
                                             uint32_t* myRows, bool* doMask)
{
    *rStart = 0U;
    *myRows = rows;
    *doMask = true;
    if (cores <= 1U)
    {
        return true;
    }
    uint32_t split = (rows + 1U) >> 1;
    split += (split & 1U);
    if (core == 0U)
    {
        *myRows = split;
        *doMask = false;
        return true;
    }
    if (core == 1U)
    {
        *rStart = split;
        *myRows = (rows > split) ? (rows - split) : 0U;
        *doMask = true;
        return true;
    }
    return false;
}

__aicore__ inline void RunSmallStride4D6(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    uint32_t rStart = 0U;
    uint32_t myRows = 0U;
    bool doMask = false;
    if (!ComputeStride4D6Slice(GetBlockIdx(), GetBlockNum(), plan.rows, &rStart, &myRows, &doMask))
    {
        return;
    }
    if (myRows == 0U)
    {
        if (doMask)
        {
            FillSmallMaskAndEmit(mask, 32768U, plan.rows * plan.patches, false, EVENT_ID3);
        }
        return;
    }
    const uint32_t rowW = plan.patches * 6U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0),
                              reinterpret_cast<__gm__ uint32_t*>(x) + rStart * plan.length, 0, 1,
                              myRows * plan.length * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (doMask)
    {
        FillSmallMaskAndEmit(mask, 32768U, plan.rows * plan.patches, false, EVENT_ID3);
    }
    BuildStride4D6Index(myRows, plan.length, plan.patches, rowW);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, myRows * rowW);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(20480U), reinterpret_cast<__ubuf__ uint32_t*>(10240U), 0U, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z) + rStart * rowW, reinterpret_cast<__ubuf__ uint32_t*>(20480U),
                    0, 1, static_cast<uint16_t>((myRows * rowW) >> 3), 0, 0);
    set_mask_norm();
}

__aicore__ inline void Pack8RowsHalfOverlap(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t patches,
                                            uint32_t lenBlks)
{
    const uint16_t dBlk = static_cast<uint16_t>(patches * 2U);
    const uint16_t sBlk = static_cast<uint16_t>(lenBlks);
    vcopy(dst, src, patches, dBlk, sBlk, 2, 1);
    vcopy(dst + 8, src + 8, patches, dBlk, sBlk, 2, 1);
}

__aicore__ inline void StepHalfOverlapSlot(__gm__ uint32_t* xBase, __gm__ uint32_t* zBase, uint32_t t, uint32_t tiles,
                                           uint32_t slot, TEventID ev, uint32_t inS, uint32_t outS, uint32_t oB,
                                           uint32_t in8W, uint32_t out8W, uint32_t patches, uint32_t lenBlks)
{
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    if (t >= 5U)
    {
        wait_flag(PIPE_MTE3, PIPE_V, ev);
    }
    Pack8RowsHalfOverlap(reinterpret_cast<__ubuf__ uint32_t*>(oB + slot * outS),
                         reinterpret_cast<__ubuf__ uint32_t*>(slot * inS), patches, lenBlks);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm(zBase + static_cast<uint64_t>(t) * out8W, reinterpret_cast<__ubuf__ uint32_t*>(oB + slot * outS), 0,
                    1, static_cast<uint16_t>(out8W >> 3), 0, 0);
    if (t + 5U < tiles)
    {
        set_flag(PIPE_MTE3, PIPE_V, ev);
        set_flag(PIPE_V, PIPE_MTE2, ev);
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(slot * inS), xBase + static_cast<uint64_t>(t + 5U) * in8W,
                        0, 1, static_cast<uint16_t>(in8W >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
    }
}

__aicore__ inline void EmitHalfOverlapLightMask(GM_ADDR mask, uint32_t core, uint32_t cores, uint32_t groups,
                                                uint32_t tiles, uint32_t rows, uint32_t patches, uint32_t mB)
{
    if (cores == 0U)
    {
        return;
    }
    const uint32_t baseG = groups / cores;
    const uint32_t remG = groups % cores;
    const bool isLight = (remG == 0U) || (tiles == baseG);
    if (!isLight)
    {
        return;
    }
    const uint32_t totL = (remG > 0U) ? (cores - remG) : cores;
    if (totL == 0U)
    {
        return;
    }
    const uint32_t lIdx = (remG > 0U) ? (core - (core * remG) / cores) : core;
    const uint32_t totM = rows * patches;
    const uint32_t mU = CeilDiv(totM, 512U);
    const uint32_t ms = ((mU * lIdx) / totL) * 512U;
    const uint32_t me = MinU32(totM, ((mU * (lIdx + 1U)) / totL) * 512U);
    RawStoreMaskVal(reinterpret_cast<__ubuf__ uint16_t*>(mB), 16384U, mask, ms, me, uint16_t{0x0101});
}

__aicore__ inline void RunHalfOverlap16S8(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t groups = plan.rows >> 3;
    const uint32_t g0 = (groups * core) / cores;
    const uint32_t g1 = (groups * (core + 1U)) / cores;
    if (g0 >= g1)
    {
        return;
    }
    const uint32_t tiles = g1 - g0;
    const uint32_t in8W = 8U * plan.length;
    const uint32_t out8W = 8U * plan.patches * 16U;
    const uint32_t inS = (in8W * 4U + 511U) & ~511U;
    const uint32_t outS = (out8W * 4U + 511U) & ~511U;
    const uint32_t oB = 5U * inS;
    const uint32_t mB = oB + 5U * outS;
    __gm__ uint32_t* xBase = reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(g0) * in8W;
    __gm__ uint32_t* zBase = reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(g0) * out8W;
    const TEventID evs[5] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4};
    const uint32_t primeCnt = MinU32(5U, tiles);
    for (uint32_t s = 0U; s < primeCnt; ++s)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>(s * inS), xBase + static_cast<uint64_t>(s) * in8W, 0, 1,
                        static_cast<uint16_t>(in8W >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, evs[s]);
        if (s == 2U)
        {
            EmitHalfOverlapLightMask(mask, core, cores, groups, tiles, plan.rows, plan.patches, mB);
        }
    }
    if (primeCnt < 3U)
    {
        EmitHalfOverlapLightMask(mask, core, cores, groups, tiles, plan.rows, plan.patches, mB);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    for (uint32_t t = 0U; t < tiles; ++t)
    {
        const uint32_t slot = t % 5U;
        StepHalfOverlapSlot(xBase, zBase, t, tiles, slot, evs[slot], inS, outS, oB, in8W, out8W, plan.patches,
                            plan.length >> 3);
    }
}

__aicore__ inline void EmitWin32(__ubuf__ uint32_t* outP, __ubuf__ uint32_t* inP, uint32_t cnt, uint32_t col,
                                 uint32_t patches)
{
    uint32_t done = 0U;
    uint32_t rCross = 0U;
    while (done < cnt)
    {
        const uint32_t take = MinU32(cnt - done, patches - col);
        vcopy(outP + done * 32U, inP + (done + rCross) * 16U, static_cast<uint8_t>(take), 1, 1, 4, 2);
        done += take;
        col = 0U;
        ++rCross;
    }
}

__aicore__ inline void EmitWideMaskLight(GM_ADDR mask, uint32_t core, uint32_t cores, uint32_t baseL, uint32_t remL,
                                         uint32_t mBase, uint32_t mRem, uint32_t kMaskB)
{
    const uint32_t totalW = (baseL * cores + remL) << 2;
    const uint32_t lid = core - remL;
    const uint32_t u0 = (lid < mRem) ? (lid * (mBase + 1U)) : (mRem * (mBase + 1U) + (lid - mRem) * mBase);
    const uint32_t uC = (lid < mRem) ? (mBase + 1U) : mBase;
    const uint32_t ms = u0 << 9;
    const uint32_t me = MinU32(totalW, (u0 + uC) << 9);
    RawStoreMaskVal(reinterpret_cast<__ubuf__ uint16_t*>(kMaskB), 16384U, mask, ms, me, uint16_t{0x0101});
}

__aicore__ inline void PrefetchWideBuckets(GM_ADDR x, const uint32_t bnd[5], const uint32_t rLo[4],
                                           const uint32_t rHiM1[4], uint32_t firstHalf, const TEventID evs[4])
{
    for (uint32_t p = 0U; p < 4U; ++p)
    {
        if (bnd[p] >= bnd[p + 1])
        {
            continue;
        }
        const uint32_t lo = (p == 0U) ? (bnd[0] + rLo[0]) : (bnd[p] + 1U + rHiM1[p - 1U]);
        const uint32_t hi = bnd[p + 1] + 1U + rHiM1[p];
        if (hi > lo)
        {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t*>((lo - firstHalf) * 64U),
                            reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(lo) * 16ULL, 0, 1,
                            static_cast<uint16_t>((hi - lo) * 2U), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, evs[p]);
    }
}

__aicore__ inline void EmitWideBuckets(GM_ADDR z, const uint32_t bnd[5], const uint32_t rLo[4], uint32_t firstHalf,
                                       uint32_t patches, const TEventID evs[4])
{
    constexpr uint32_t kInBytes = 36864U;
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    for (uint32_t p = 0U; p < 4U; ++p)
    {
        if (bnd[p] >= bnd[p + 1])
        {
            continue;
        }
        const uint32_t cnt = bnd[p + 1] - bnd[p];
        __ubuf__ uint32_t* inP = reinterpret_cast<__ubuf__ uint32_t*>((bnd[p] + rLo[p] - firstHalf) * 64U);
        __ubuf__ uint32_t* outP = reinterpret_cast<__ubuf__ uint32_t*>(kInBytes + (bnd[p] - bnd[0]) * 128U);
        wait_flag(PIPE_MTE2, PIPE_V, evs[p]);
        EmitWin32(outP, inP, cnt, bnd[p] - rLo[p] * patches, patches);
        set_flag(PIPE_V, PIPE_MTE3, evs[p]);
        wait_flag(PIPE_V, PIPE_MTE3, evs[p]);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(bnd[p]) * 32ULL, outP, 0, 1,
                        static_cast<uint16_t>(cnt * 4U), 0, 0);
    }
}

__aicore__ inline void RunWideOverlap32S16(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t baseL = plan.param1;
    const uint32_t remL = plan.param2;
    const bool isHeavy = (core < remL);
    const uint32_t l0 = isHeavy ? (core * (baseL + 1U)) : (remL * (baseL + 1U) + (core - remL) * baseL);
    const uint32_t lCnt = isHeavy ? (baseL + 1U) : baseL;
    if (lCnt == 0U)
    {
        return;
    }
    const uint32_t first = l0 << 2;
    const uint32_t end = (l0 + lCnt) << 2;
    const uint32_t b1 = first + MinU32(32U, end - first);
    const uint32_t b2 = b1 + MinU32(124U, end - b1);
    const uint32_t b3 = b2 + MinU32(126U, end - b2);
    const uint32_t bnd[5] = {first, b1, b2, b3, end};
    uint32_t rLo[4] = {0U, 0U, 0U, 0U};
    uint32_t rHiM1[4] = {0U, 0U, 0U, 0U};
    for (uint32_t i = 0U; i < 4U; ++i)
    {
        rLo[i] = WideRowOf(bnd[i], plan.patches, plan.param0);
        rHiM1[i] = (bnd[i] < bnd[i + 1]) ? WideRowOf(bnd[i + 1] - 1U, plan.patches, plan.param0) : rLo[i];
    }
    const uint32_t firstHalf = first + rLo[0];
    const TEventID evs[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    PrefetchWideBuckets(x, bnd, rLo, rHiM1, firstHalf, evs);
    if (!isHeavy)
    {
        EmitWideMaskLight(mask, core, cores, baseL, remL, plan.param3, plan.param4, 36864U + 65536U);
    }
    EmitWideBuckets(z, bnd, rLo, firstHalf, plan.patches, evs);
}

__aicore__ inline void RunVredD8S3Chunk(GM_ADDR z, uint32_t r0, uint32_t off, uint32_t cn, uint32_t b, uint32_t rc,
                                        uint32_t length, uint32_t rowW, uint32_t pc0)
{
    constexpr uint32_t kM0 = 16384U;
    constexpr uint32_t kM1 = 16640U;
    constexpr uint32_t kM2 = 16896U;
    const uint32_t pBase = (b != 0U) ? 29696U : 17408U;
    const uint32_t outB = (b != 0U) ? 50176U : 41984U;
    const TEventID evVM = (b != 0U) ? EVENT_ID1 : EVENT_ID0;
    const TEventID evMV = (b != 0U) ? EVENT_ID3 : EVENT_ID2;
    __ubuf__ uint32_t* inP = reinterpret_cast<__ubuf__ uint32_t*>(off * length * 4U);
    __ubuf__ uint32_t* p0 = reinterpret_cast<__ubuf__ uint32_t*>(pBase);
    __ubuf__ uint32_t* p1 = reinterpret_cast<__ubuf__ uint32_t*>(pBase + 4096U);
    __ubuf__ uint32_t* p2 = reinterpret_cast<__ubuf__ uint32_t*>(pBase + 8192U);

    set_mask_count();
    set_vector_mask(0ULL, cn * length);
    vreducev2(p0, inP, reinterpret_cast<__ubuf__ uint32_t*>(kM0), 1, 1, 0, 8, 0);
    vreducev2(p1, inP, reinterpret_cast<__ubuf__ uint32_t*>(kM1), 1, 1, 0, 8, 0);
    vreducev2(p2, inP, reinterpret_cast<__ubuf__ uint32_t*>(kM2), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    if (off >= 16U)
    {
        wait_flag(PIPE_MTE3, PIPE_V, evMV);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t g = static_cast<uint8_t>(CeilDiv(cn * pc0, 8U));
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outB), p0, g, 3, 1, 24, 8);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outB + 32U), p1, g, 3, 1, 24, 8);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outB + 64U), p2, g, 3, 1, 24, 8);
    set_flag(PIPE_V, PIPE_MTE3, evVM);
    wait_flag(PIPE_V, PIPE_MTE3, evVM);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(r0 + off) * rowW,
                    reinterpret_cast<__ubuf__ uint32_t*>(outB), 0, 1, static_cast<uint16_t>((cn * rowW) >> 3), 0, 0);
    if (off + 16U < rc)
    {
        set_flag(PIPE_MTE3, PIPE_V, evMV);
    }
}

__aicore__ inline void RunVredD8S3(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t rpc = plan.param0;
    const uint32_t r0 = core * rpc;
    if (r0 >= plan.rows)
    {
        return;
    }
    const uint32_t rc = MinU32(rpc, plan.rows - r0);
    LoadWordsFast(reinterpret_cast<__ubuf__ uint32_t*>(0), reinterpret_cast<__gm__ uint32_t*>(x), r0 * plan.length,
                  rc * plan.length);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t slack = plan.param1;
    const uint32_t mOff = (slack != 0U) ? 0U : (r0 * plan.patches);
    const uint32_t mBytes =
        (slack != 0U) ? ((core == cores - 1U) ? (plan.rows * plan.patches) : 0U) : (rc * plan.patches);
    RawStoreMaskVal(reinterpret_cast<__ubuf__ uint16_t*>(58368U), 16384U, mask, mOff, mOff + mBytes, uint16_t{0x0101});

    Pack3MasksZeroSpill(16384U, MinU32(8U, rc), plan.length, plan.param2);
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t rowW = plan.patches * 8U;
    for (uint32_t off = 0U, b = 0U; off < rc; off += 8U, b ^= 1U)
    {
        RunVredD8S3Chunk(z, r0, off, MinU32(8U, rc - off), b, rc, plan.length, rowW, plan.param2);
    }
}

__aicore__ inline void RunGeneralShort(GM_ADDR x, GM_ADDR z, uint32_t r0, uint32_t r1, const KernelTiling& plan)
{
    for (uint32_t r = r0; r < r1; ++r)
    {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0),
                                  reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(r) * plan.length, 0, 1,
                                  plan.length * 4U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        __ubuf__ uint32_t* inP = reinterpret_cast<__ubuf__ uint32_t*>(0);
        __ubuf__ uint32_t* outP = reinterpret_cast<__ubuf__ uint32_t*>(4096U);
        const uint32_t fill = (plan.padMode != 0U) ? inP[plan.length - 1U] : 0U;
        for (uint32_t d = 0U; d < plan.patchLen; ++d)
        {
            outP[d] = (d < plan.length) ? inP[d] : fill;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(r) * plan.patchLen,
                                  outP, 0, 1, plan.patchLen * 4U, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunGeneralLongRow(GM_ADDR x, GM_ADDR z, uint32_t r, uint32_t inBytes, uint32_t outCap,
                                         const KernelTiling& plan)
{
    const uint64_t rowW = static_cast<uint64_t>(plan.patches) * plan.patchLen;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(0),
                              reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(r) * plan.length, 0, 1,
                              plan.length * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ uint32_t* inP = reinterpret_cast<__ubuf__ uint32_t*>(0);
    __ubuf__ uint32_t* outP = reinterpret_cast<__ubuf__ uint32_t*>(inBytes);
    for (uint32_t p0 = 0U; p0 < plan.patches; p0 += outCap)
    {
        const uint32_t cnt = MinU32(outCap, plan.patches - p0);
        for (uint32_t p = 0U; p < cnt; ++p)
        {
            const uint32_t srcBase = (p0 + p) * plan.stride;
            for (uint32_t d = 0U; d < plan.patchLen; ++d)
            {
                outP[p * plan.patchLen + d] = inP[srcBase + d];
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<uint64_t>(r) * rowW + p0 * plan.patchLen, outP, 0, 1,
            cnt * plan.patchLen * 4U, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void RunGeneral(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U || plan.patchLen == 0U)
    {
        return;
    }
    const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(plan.rows) * core) / cores);
    const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(plan.rows) * (core + 1U)) / cores);
    const uint32_t totalM = plan.rows * plan.patches;
    const uint32_t mU = CeilDiv(totalM, 32U);
    const uint32_t ms = static_cast<uint32_t>((static_cast<uint64_t>(mU) * core) / cores) * 32U;
    const uint32_t me = MinU32(totalM, static_cast<uint32_t>((static_cast<uint64_t>(mU) * (core + 1U)) / cores) * 32U);
    const uint16_t maskVal = (plan.length < plan.patchLen) ? uint16_t{0} : uint16_t{0x0101};
    RawStoreMaskVal(reinterpret_cast<__ubuf__ uint16_t*>(131072U), 16384U, mask, ms, me, maskVal);
    if (plan.length < plan.patchLen)
    {
        RunGeneralShort(x, z, r0, r1, plan);
        return;
    }
    const uint32_t inBytes = ((plan.length * 4U) + 511U) & ~511U;
    const uint32_t outCap = (131072U > inBytes) ? ((131072U - inBytes) / (plan.patchLen * 4U)) : 0U;
    if (outCap == 0U)
    {
        return;
    }
    for (uint32_t r = r0; r < r1; ++r)
    {
        RunGeneralLongRow(x, z, r, inBytes, outCap, plan);
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecutePatchEmbedOverlap(GM_ADDR x, GM_ADDR z, GM_ADDR mask, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    switch (plan.pathKey)
    {
        case kSmallFlat:
            RunSmallFlat(x, z, mask, plan);
            return;
        case kMidFlat:
            RunMidFlat(x, z, mask, plan);
            return;
        case kFlatStream:
            RunFlatStream(x, z, mask, plan);
            return;
        case kPadSmall:
            RunPadSmall(x, z, mask, plan);
            return;
        case kTinyOverlap:
            RunTinyOverlap(x, z, mask, plan);
            return;
        case kUnitStrideD8:
            RunUnitStrideD8(x, z, mask, plan);
            return;
        case kSmallStride4D6:
            RunSmallStride4D6(x, z, mask, plan);
            return;
        case kHalfOverlap16S8:
            RunHalfOverlap16S8(x, z, mask, plan);
            return;
        case kWideOverlap32S16:
            RunWideOverlap32S16(x, z, mask, plan);
            return;
        case kVredD8S3:
            RunVredD8S3(x, z, mask, plan);
            return;
        default:
            RunGeneral(x, z, mask, plan);
            return;
    }
#else
    (void)x;
    (void)z;
    (void)mask;
    (void)plan;
#endif
}

}  // namespace peo_impl

#ifndef PATCH_EMBED_OVERLAP_OPP

extern "C" __global__ __aicore__ void patch_embed_overlap_kernel(GM_ADDR x, GM_ADDR z, GM_ADDR padMask, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const peo_impl::KernelTiling plan =
        peo_impl::LoadKernelTiling(reinterpret_cast<const __gm__ peo_impl::KernelTiling*>(tiling));
    peo_impl::ExecutePatchEmbedOverlap(x, z, padMask, plan);
}

extern "C" void patch_embed_overlap_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, uint8_t* z,
                                              uint8_t* padMask, const uint8_t* tiling)
{
    patch_embed_overlap_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(x), z, padMask,
                                                              const_cast<uint8_t*>(tiling));
}

#endif  // PATCH_EMBED_OVERLAP_OPP
