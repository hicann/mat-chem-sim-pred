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

#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__) && !defined(L2_CACHE_HINT)
#define L2_CACHE_HINT 1
#endif
#include "kernel_operator.h"
#include "quant_scale_calib_tiling.h"

#include "qsc_multi_zws_p2.h"

extern "C" __global__ __aicore__ void quant_tiny_general(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantTinyGeneralBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_tiny_m0_small(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantTinyM0SmallBody(xGm, sGm, zGm, qGm, meta, invDenomHi);
#endif
}

extern "C" __global__ __aicore__ void quant_tiny_sym_fast(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantTinySymFastBody(xGm, sGm, zGm, qGm, meta, invDenomHi);
#endif
}

extern "C" __global__ __aicore__ void quant_tiny_asym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantTinyAsymBody(xGm, sGm, zGm, qGm, meta, invDenomHi);
#endif
}

extern "C" __global__ __aicore__ void quant_pct_2a(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta, float invDenomHi, float denomF,
    float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantPct2ABody(xGm, sGm, zGm, qGm, meta, invDenomHi, denomF, w0mF, w1mF, qLoF, oneMinusQHiF);
#endif
}

extern "C" __global__ __aicore__ void quant_pct_2b(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta1, uint64_t meta2, float invDenomHi,
    float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::Pct2BBody(xGm, sGm, zGm, qGm, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF);
#endif
}

extern "C" __global__ __aicore__ void quant_pct_2b_h32_s4(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta, float invDenomHi, float w0mF, float w1mF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantPct2BH32S4Body(xGm, sGm, zGm, qGm, meta, invDenomHi, w0mF, w1mF);
#endif
}

extern "C" __global__ __aicore__ void quant_pct_2c(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantPct2CBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_wide_sp256_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantWideSp256SymBody(xGm, sGm, zGm, qGm, meta, invDenomHi);
#endif
}

extern "C" __global__ __aicore__ void quant_wide_sp_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantWideSpSymBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_wide_sp_asym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantWideSpAsymBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_wide_db_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantWideDbSymBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_wide_db_asym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantWideDbAsymBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_smallc_stream(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantSmallCStreamBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_pct_large(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantPctLargeBody(xGm, sGm, zGm, qGm, args);
#endif
}

extern "C" __global__ __aicore__ void quant_rowsplit_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantRowSplitSymBody(xGm, sGm, zGm, qGm, rcPacked, cfgPacked, qHiF, qLoDivF);
#endif
}

extern "C" __global__ __aicore__ void quant_rowsplit_asym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantRowSplitAsymBody(xGm, sGm, zGm, qGm, rcPacked, cfgPacked, qHiF, qLoDivF);
#endif
}

extern "C" __global__ __aicore__ void quant_multi_zws_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t gsModeQ, float qHiF, float qLoDivF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantMultiZwsSymBody<256U>(xGm, sGm, zGm, qGm, rcPacked, gsModeQ, qHiF, qLoDivF);
#endif
}

extern "C" __global__ __aicore__ void quant_multi_zws512_sym(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t gsModeQ, float qHiF, float qLoDivF)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    QuantV4::QuantMultiZwsSymBody<512U>(xGm, sGm, zGm, qGm, rcPacked, gsModeQ, qHiF, qLoDivF);
#endif
}
