/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_AIV_STRIP_H_
#define BODY_SLICE_AIV_STRIP_H_

#include "body_slice_common.h"

namespace body_slice_detail
{
__aicore__ inline bool ValidateAndNormOrigins(__ubuf__ int32_t* ust, const Packed3DArgs& a,
                                              uint32_t b_lo, uint32_t b_hi,
                                              bool ptr_al32, bool& all_s2_al32)
{
    all_s2_al32 = ptr_al32;
    bool bounds_ok = true;
    for (uint32_t bb = b_lo; bb <= b_hi; ++bb) {
        uint32_t mo = bb * 3U;
        int32_t v0 = ls_fix_neg_origin(ust[mo], static_cast<int32_t>(a.D1));
        int32_t v1 = ls_fix_neg_origin(ust[mo + 1U], static_cast<int32_t>(a.D2));
        int32_t v2 = ls_fix_neg_origin(ust[mo + 2U], static_cast<int32_t>(a.D3));
        ust[mo] = v0;
        ust[mo + 1U] = v1;
        ust[mo + 2U] = v2;
        bool inBnd = (v0 + static_cast<int32_t>(a.S1) <= static_cast<int32_t>(a.D1)) &&
                     (v1 + static_cast<int32_t>(a.S2) <= static_cast<int32_t>(a.D2)) &&
                     (v2 + static_cast<int32_t>(a.S3) <= static_cast<int32_t>(a.D3));
        if (!inBnd) {
            bounds_ok = false;
        }
        if (((static_cast<int64_t>(v2) * a.eb) & 31LL) != 0LL) {
            all_s2_al32 = false;
        }
    }
    return bounds_ok;
}

struct StripRdCursor
{
    uint32_t b, i, j, done, s;
    int64_t a0, a1;
    uint32_t seg_pack;
};

struct StripWrCursor
{
    uint32_t b, i, j, done, s, s2_w;
};

__aicore__ inline void PrefetchStripStep(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                         const Packed3DArgs& a, uint16_t d3_blk, uint32_t rown,
                                         StripRdCursor& rd)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t S2u = static_cast<uint32_t>(a.S2);
    uint32_t in_rb = static_cast<uint32_t>(d3_blk) << 5;
    int64_t d3_w = static_cast<int64_t>(d3_blk) * 8LL;
    int64_t d23_w = a.D2 * d3_w;
    uint32_t cap = (rd.s == 0U) ? 16U : 64U;
    uint32_t step = (S2u - rd.j > cap) ? cap : (S2u - rd.j);
    if (step > rown - rd.done) {
        step = rown - rd.done;
    }
    int64_t xoff = (static_cast<int64_t>(rd.b) * a.D1 + rd.a0 + rd.i) * d23_w + (rd.a1 + rd.j) * d3_w;
    uint32_t rsl = rd.s & 3U;
    copy_gm_to_ubuf(ub_ptr_off<uint32_t>(rd.done * in_rb),
                    const_cast<__gm__ uint32_t*>(x) + xoff, 0, 1, static_cast<uint16_t>(step * d3_blk), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(rsl));
    uint32_t sh = rsl << 3;
    rd.seg_pack = (rd.seg_pack & ~(0xFFU << sh)) | (step << sh);
    rd.done += step;
    rd.j += step;
    ++rd.s;
    if (rd.j == S2u && rd.done < rown) {
        rd.j = 0U;
        if (++rd.i == a.S1) {
            rd.i = 0U;
            ++rd.b;
            rd.a0 = ust[rd.b * 3U];
            rd.a1 = ust[rd.b * 3U + 1U];
        }
    }
#else
    (void)x; (void)ust; (void)a; (void)d3_blk; (void)rown; (void)rd;
#endif
}

__aicore__ inline void ConsumeStripStep(__ubuf__ const int32_t* ust, __gm__ uint32_t* y,
                                        const Packed3DArgs& a, uint16_t d3_blk, uint16_t s3_blk,
                                        uint32_t row0, uint32_t rown, uint32_t seg_pack, StripWrCursor& wr)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t in_rb = static_cast<uint32_t>(d3_blk) << 5;
    uint32_t out_rb = static_cast<uint32_t>(s3_blk) << 5;
    uint32_t out_ub = rown * in_rb;
    uint32_t wsl = wr.s & 3U;
    event_t ev = static_cast<event_t>(wsl);
    uint32_t wstep = (seg_pack >> (wsl << 3)) & 0xFFU;
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    vcopy(ub_ptr_off<uint32_t>(out_ub + wr.done * out_rb),
          ub_ptr_off<uint32_t>(wr.done * in_rb) + wr.s2_w,
          static_cast<uint8_t>(wstep), 1, 1, s3_blk, d3_blk);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm(y + static_cast<int64_t>(row0 + wr.done) * (static_cast<int64_t>(s3_blk) * 8LL),
                    ub_ptr_off<uint32_t>(out_ub + wr.done * out_rb),
                    0, 1, static_cast<uint16_t>(wstep * s3_blk), 0, 0);
    wr.done += wstep;
    wr.j += wstep;
    ++wr.s;
    if (wr.j == static_cast<uint32_t>(a.S2) && wr.done < rown) {
        wr.j = 0U;
        if (++wr.i == a.S1) {
            wr.i = 0U;
            ++wr.b;
            wr.s2_w = static_cast<uint32_t>((static_cast<int64_t>(ust[wr.b * 3U + 2U]) * a.eb) >> 2);
        }
    }
#else
    (void)ust; (void)y; (void)a; (void)d3_blk; (void)s3_blk;
    (void)row0; (void)rown; (void)seg_pack; (void)wr;
#endif
}

__aicore__ inline void RunStripVcopyLoop(__gm__ const uint32_t* x, __ubuf__ const int32_t* ust,
                                         __gm__ uint32_t* y, const Packed3DArgs& a,
                                         uint32_t rb0, uint32_t ri0, uint32_t rj0,
                                         uint32_t row0, uint32_t rown)
{
    uint16_t d3_blk = static_cast<uint16_t>((a.D3 * a.eb) >> 5);
    uint16_t s3_blk = static_cast<uint16_t>((a.S3 * a.eb) >> 5);
    StripRdCursor rd{rb0, ri0, rj0, 0U, 0U, ust[rb0 * 3U], ust[rb0 * 3U + 1U], 0U};
    uint32_t s2_w = static_cast<uint32_t>((static_cast<int64_t>(ust[rb0 * 3U + 2U]) * a.eb) >> 2);
    StripWrCursor wr{rb0, ri0, rj0, 0U, 0U, s2_w};
    #pragma unroll(1)
    while (wr.done < rown) {
        #pragma unroll(1)
        while (rd.done < rown && rd.s < wr.s + 2U) {
            PrefetchStripStep(x, ust, a, d3_blk, rown, rd);
        }
        ConsumeStripStep(ust, y, a, d3_blk, s3_blk, row0, rown, rd.seg_pack, wr);
    }
}

struct StripBlockRange
{
    uint32_t bid, nb, row0, rown, gp0, rb0, b_hi;
};

__aicore__ inline StripBlockRange ComputeStripBlockRange(const Packed3DArgs& a)
{
    StripBlockRange r{};
#if BS_HAS_AIV_INTRINSICS
    r.bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    r.nb = static_cast<uint32_t>(AscendC::GetBlockNum());
    uint32_t S2u = static_cast<uint32_t>(a.S2);
    uint32_t n_st = (a.B * a.S1) * (S2u >> 3);
    uint32_t q_st = SafeDivU32(n_st, r.nb);
    uint32_t r_st = SafeModU32(n_st, r.nb);
    r.row0 = (r.bid * q_st + ((r.bid < r_st) ? r.bid : r_st)) << 3;
    r.rown = (q_st + ((r.bid < r_st) ? 1U : 0U)) << 3;
    if (r.rown > 0U) {
        r.gp0 = SafeDivU32(r.row0, S2u);
        r.rb0 = (a.B == 1U) ? 0U : SafeDivU32(r.gp0, a.S1);
        r.b_hi = (a.B == 1U) ? 0U : SafeDivU32(SafeDivU32(r.row0 + r.rown - 1U, S2u), a.S1);
    }
#else
    (void)a;
#endif
    return r;
}

__aicore__ inline void k_ls39b_strip_vcopy(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
#if BS_HAS_AIV_INTRINSICS
    Packed3DArgs a = DecodePacked3DArgs(pBD1, pD23S1, pS23_f16);
    __ubuf__ int32_t* ust = ub_ptr_off<int32_t>(kUbStBuf);
    __ubuf__ int32_t* usp = ub_ptr_off<int32_t>(kUbSpBuf);
    uint16_t m_nb = static_cast<uint16_t>((a.B * 12U + 31U) >> 5);
    copy_gm_to_ubuf(ust, const_cast<__gm__ int32_t*>(st), 0, 1, m_nb, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    copy_gm_to_ubuf(usp, const_cast<__gm__ int32_t*>(sp), 0, 1, m_nb, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);

    StripBlockRange r = ComputeStripBlockRange(a);
    SetS3BlockMask(static_cast<uint16_t>((a.S3 * a.eb) >> 5));
    if (r.rown == 0U) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    bool ptr_al32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    bool all_s2_al32 = false;
    bool geom_ok = ValidateAndNormOrigins(ust, a, r.rb0, r.b_hi, ptr_al32, all_s2_al32) && all_s2_al32;
    if (__builtin_expect(geom_ok, 1)) {
        uint32_t ri0 = (a.B == 1U) ? r.gp0 : (r.gp0 - r.rb0 * a.S1);
        RunStripVcopyLoop(x, ust, y, a, r.rb0, ri0, r.row0 - r.gp0 * static_cast<uint32_t>(a.S2), r.row0, r.rown);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if (__builtin_expect(AllUnitSteps(usp, r.rb0, r.b_hi, 0U), 1)) {
            return;
        }
        pipe_barrier(PIPE_ALL);
        ls39b_cold::ls_strip_fallback<0>(x, st, sp, y, ust, a.B, a.D1, a.D2, a.D3,
                                         a.S1, a.S2, a.S3, a.is_f16, r.bid, r.nb, 0U);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    ls39b_cold::ls_strip_fallback<0>(x, st, sp, y, ust, a.B, a.D1, a.D2, a.D3, a.S1, a.S2, a.S3,
                                     a.is_f16, r.bid, r.nb, AllUnitSteps(usp, r.rb0, r.b_hi, 0U) ? 1U : 0U);
#else
    (void)x; (void)st; (void)sp; (void)y; (void)pBD1; (void)pD23S1; (void)pS23_f16;
#endif
}

}  // namespace body_slice_detail

#endif  // BODY_SLICE_AIV_STRIP_H_
