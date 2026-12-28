/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_scale_calib_host.h"
#include "quant_scale_calib_tiling.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_quant_tiny_general(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_tiny_m0_small(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi);
uint32_t aclrtlaunch_quant_tiny_sym_fast(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi);
uint32_t aclrtlaunch_quant_tiny_asym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi);
uint32_t aclrtlaunch_quant_pct_2a(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi, float denomF, float w0mF, float w1mF, float qLoF, float oneMinusQHiF);
uint32_t aclrtlaunch_quant_pct_2b(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF);
uint32_t aclrtlaunch_quant_pct_2b_h32_s4(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi, float w0mF, float w1mF);
uint32_t aclrtlaunch_quant_pct_2c(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantPctArgs* args);
uint32_t aclrtlaunch_quant_wide_sp256_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t meta, float invDenomHi);
uint32_t aclrtlaunch_quant_wide_sp_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_wide_sp_asym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_wide_db_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_wide_db_asym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_smallc_stream(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantArgs* args);
uint32_t aclrtlaunch_quant_pct_large(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, QuantPctArgs* args);
uint32_t aclrtlaunch_quant_rowsplit_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF);
uint32_t aclrtlaunch_quant_rowsplit_asym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF);
uint32_t aclrtlaunch_quant_multi_zws_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t rcPacked, uint64_t gsModeQ, float qHiF, float qLoDivF);
uint32_t aclrtlaunch_quant_multi_zws512_sym(uint32_t blockDim, aclrtStream stream, void* xGm, void* sGm, void* zGm, void* qGm, uint64_t rcPacked, uint64_t gsModeQ, float qHiF, float qLoDivF);
}

namespace {

struct QscDispatchCtx {
    void* x;
    void* scale;
    void* zp;
    void* q;
    aclrtStream stream;
    uint32_t rows;
    uint32_t channels;
    uint64_t total;
    int64_t mode;
    int64_t qmin;
    int64_t qmax;
    float percentile;
    int64_t availCores;
    uint32_t fullCores;
    uint32_t wave1Cap;
    uint32_t maxCores;
    float invDenomHi;
    float denomF;
    float qminF;
    float qmaxF;
    float qHiF;
    float qLoDivF;
    bool div64;
    bool alAll32;
    int64_t l2Bytes;
    uint64_t totalRwBytes;
    uint16_t outNcFlag;
};

struct QscPctBounds {
    double qLoD;
    double qHiD;
    double oneMinusQHiD;
    double nm1;
    double pos0D;
    double pos1D;
    uint32_t k0Full;
    uint32_t k1Full;
    uint32_t k0b;
    uint32_t k1b;
};

inline int32_t QscAclStatus(uint32_t launchRc)
{
    return (launchRc == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchRc);
}

inline uint32_t QscFloatBits(float val)
{
    union {
        float f;
        uint32_t u;
    } conv{val};
    return conv.u;
}

inline float QscBitsFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } conv{bits};
    return conv.f;
}

inline uint64_t QscDoubleBits(double val)
{
    union {
        double d;
        uint64_t u;
    } conv{val};
    return conv.u;
}

inline int64_t QscQueryL2Bytes()
{
    static int64_t qscCachedL2 = 0;
    if (qscCachedL2 > 0) {
        return qscCachedL2;
    }
    int32_t qscDevId = 0;
    int64_t qscL2Size = 0;
    const bool gotDev = (aclrtGetDevice(&qscDevId) == ACL_SUCCESS);
    const bool gotInfo = gotDev &&
        (aclrtGetDeviceInfo(static_cast<uint32_t>(qscDevId),
                            ACL_DEV_ATTR_L2_CACHE_SIZE, &qscL2Size) == ACL_SUCCESS);
    qscCachedL2 = (gotInfo && qscL2Size > 0) ? qscL2Size : 100663296LL;
    return qscCachedL2;
}

inline uint32_t QscChannelLog2(uint32_t ch)
{
    uint32_t log2Val = 0U;
    while ((1U << log2Val) < ch) {
        ++log2Val;
    }
    return log2Val;
}

inline QuantArgs QscBuildQuantArgs(
    const QscDispatchCtx& ctx, uint16_t tileC, uint16_t numGroups,
    uint16_t packRows, uint16_t outNc)
{
    QuantArgs args{};
    args.rows = ctx.rows;
    args.channels = static_cast<uint16_t>(ctx.channels);
    args.mode = static_cast<uint16_t>(ctx.mode);
    args.qmin = static_cast<int16_t>(ctx.qmin);
    args.qmax = static_cast<int16_t>(ctx.qmax);
    args.tileC = tileC;
    args.numGroups = numGroups;
    args.packRows = packRows;
    args.pad = outNc;
    args.invDenomHi = ctx.invDenomHi;
    args.denomF = ctx.denomF;
    args.qminF = ctx.qminF;
    args.qmaxF = ctx.qmaxF;
    args.qHiF = ctx.qHiF;
    args.qLoDivF = ctx.qLoDivF;
    return args;
}

inline bool QscValidatePtrsAndQuant(
    void* x, void* scale, void* zp, void* q,
    int64_t mode, int64_t qmin, int64_t qmax,
    int64_t availableCoreNum, void* stream)
{
    if (!x || !scale || !zp || !q || !stream || availableCoreNum <= 0) {
        return false;
    }
    return mode >= 0 && mode <= 3 && qmin >= -128 && qmax <= 127 && qmax >= 1 && qmin < qmax;
}

inline bool QscValidateArgs(
    void* x, void* scale, void* zp, void* q,
    int64_t rowsIn, int64_t channelsIn,
    int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    int64_t availableCoreNum, void* stream)
{
    if (!QscValidatePtrsAndQuant(x, scale, zp, q, mode, qmin, qmax, availableCoreNum, stream)) {
        return false;
    }
    if (rowsIn < 1 || channelsIn < 1 || channelsIn > 8192) {
        return false;
    }
    if (static_cast<uint64_t>(rowsIn) > (1ULL << 26) / static_cast<uint64_t>(channelsIn)) {
        return false;
    }
    if (mode == 2 && (!std::isfinite(percentile) || percentile < 50.0f ||
                      percentile >= 100.0f || rowsIn > (1LL << 22))) {
        return false;
    }
    return true;
}

inline QscDispatchCtx QscInitCtx(
    void* x, void* scale, void* zp, void* q,
    int64_t rowsIn, int64_t channelsIn,
    int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    int64_t availableCoreNum, void* stream)
{
    QscDispatchCtx ctx{};
    ctx.x = x;
    ctx.scale = scale;
    ctx.zp = zp;
    ctx.q = q;
    ctx.stream = reinterpret_cast<aclrtStream>(stream);
    ctx.rows = static_cast<uint32_t>(rowsIn);
    ctx.channels = static_cast<uint32_t>(channelsIn);
    ctx.total = static_cast<uint64_t>(ctx.rows) * static_cast<uint64_t>(ctx.channels);
    ctx.mode = mode;
    ctx.qmin = qmin;
    ctx.qmax = qmax;
    ctx.percentile = percentile;
    ctx.availCores = availableCoreNum;
    const double denomD = static_cast<double>((mode == 1) ? (qmax - qmin) : qmax);
    const double invDenomD = 1.0 / denomD;
    ctx.invDenomHi = static_cast<float>(invDenomD);
    ctx.qHiF = QscBitsFloat(QscFloatBits(ctx.invDenomHi) & 0xFFFFF000U);
    ctx.qLoDivF = static_cast<float>(invDenomD - static_cast<double>(ctx.qHiF));
    ctx.denomF = static_cast<float>(denomD);
    ctx.qminF = static_cast<float>(qmin);
    ctx.qmaxF = static_cast<float>(qmax);
    ctx.div64 = (ctx.channels <= 64U) && ((64U % ctx.channels) == 0U);
    return ctx;
}

inline void QscInitLargeCtx(QscDispatchCtx& ctx)
{
    ctx.fullCores = static_cast<uint32_t>(ctx.availCores);
    const uint32_t singleWave = (ctx.fullCores >= 2U) ? (ctx.fullCores >> 1) : 1U;
    ctx.wave1Cap = (ctx.fullCores > 20U) ? singleWave : ctx.fullCores;
    uint32_t maxCores = (ctx.total >= (2ULL << 20)) ? ctx.fullCores : ctx.wave1Cap;
    uint32_t l2MaxCores = static_cast<uint32_t>(ctx.total >> 9);
    if (l2MaxCores < 1U) {
        l2MaxCores = 1U;
    }
    if (maxCores > l2MaxCores) {
        maxCores = l2MaxCores;
    }
    ctx.maxCores = (maxCores < 1U) ? 1U : maxCores;
    const uintptr_t ptrOr = reinterpret_cast<uintptr_t>(ctx.x) |
        reinterpret_cast<uintptr_t>(ctx.scale) |
        reinterpret_cast<uintptr_t>(ctx.zp) |
        reinterpret_cast<uintptr_t>(ctx.q);
    ctx.alAll32 = ((ptrOr & 31ULL) == 0ULL);
    ctx.l2Bytes = QscQueryL2Bytes();
    ctx.totalRwBytes = ctx.total * 5ULL;
    ctx.outNcFlag = (ctx.totalRwBytes > (static_cast<uint64_t>(ctx.l2Bytes) >> 1)) ? 1U : 0U;
}

inline QscPctBounds QscComputePctBounds(uint32_t rows, float percentile)
{
    QscPctBounds b{};
    const double pctD = static_cast<double>(percentile);
    b.qLoD = (100.0 - pctD) / 100.0;
    b.qHiD = pctD / 100.0;
    b.oneMinusQHiD = 1.0 - b.qHiD;
    b.nm1 = static_cast<double>(rows > 0U ? (rows - 1U) : 0U);
    b.pos0D = b.nm1 * b.qLoD;
    b.pos1D = b.nm1 * b.qHiD;
    b.k0Full = static_cast<uint32_t>(b.pos0D);
    b.k1Full = static_cast<uint32_t>(b.pos1D);
    if (rows > 0U && b.k0Full >= rows - 1U) {
        b.k0Full = rows - 1U;
    }
    if (rows > 0U && b.k1Full >= rows - 1U) {
        b.k1Full = rows - 1U;
    }
    b.k0b = (b.k0Full + 1U < rows) ? (b.k0Full + 1U) : b.k0Full;
    b.k1b = (b.k1Full + 1U < rows) ? (b.k1Full + 1U) : b.k1Full;
    return b;
}

inline bool QscTryLaunchTinyPct2A(
    const QscDispatchCtx& ctx, const QscPctBounds& b,
    uint32_t xAl, uint32_t sAl, uint32_t qAl, int32_t& rc)
{
    const bool ok = ctx.div64 && ctx.rows >= 2U && b.pos0D < 0.999999 &&
        xAl && qAl && (ctx.channels < 8U || sAl) && ((ctx.total & 31ULL) == 0ULL);
    if (!ok) {
        return false;
    }
    const double w0D = b.pos0D;
    const double w1RemD = (b.nm1 > b.pos1D) ? (b.nm1 - b.pos1D) : 0.0;
    const uint32_t lerpFlags = ((w0D < 0.5) ? 1U : 0U) | ((w1RemD < 0.5) ? 2U : 0U);
    const float w0mF = static_cast<float>((w0D < 0.5) ? w0D : (1.0 - w0D));
    const float w1mF = static_cast<float>((w1RemD < 0.5) ? w1RemD : (1.0 - w1RemD));
    const uint64_t meta2a = static_cast<uint64_t>(static_cast<uint16_t>(ctx.rows)) |
        (static_cast<uint64_t>(static_cast<uint8_t>(ctx.channels)) << 16) |
        (static_cast<uint64_t>(static_cast<uint8_t>(lerpFlags)) << 24) |
        (static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(ctx.qmin))) << 32) |
        (static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(ctx.qmax))) << 48);
    rc = QscAclStatus(aclrtlaunch_quant_pct_2a(
        1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, meta2a, ctx.invDenomHi, ctx.denomF,
        w0mF, w1mF, static_cast<float>(b.qLoD), static_cast<float>(b.oneMinusQHiD)));
    return true;
}

inline int32_t QscLaunchTinyPct2BDispatch(
    const QscDispatchCtx& ctx, const QscPctBounds& b,
    uint32_t lerpFlags, float w0mF, float w1mF, bool shard4)
{
    const bool useH32S4 = shard4 && ctx.channels == 4U &&
        (ctx.rows == 1024U || ctx.rows == 2048U) &&
        ((reinterpret_cast<uintptr_t>(ctx.x) & 31U) == 0U);
    if (useH32S4) {
        const uint64_t h32Meta = (ctx.rows == 2048U ? 1ULL : 0ULL) |
            (static_cast<uint64_t>(b.k0Full & 0xFFFU) << 1) |
            (static_cast<uint64_t>(b.k1Full & 0xFFFU) << 13) |
            (static_cast<uint64_t>(lerpFlags & 3U) << 25) |
            (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) << 27) |
            (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 35);
        return QscAclStatus(aclrtlaunch_quant_pct_2b_h32_s4(
            4U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, h32Meta, ctx.invDenomHi, w0mF, w1mF));
    }
    const uint64_t meta1 = static_cast<uint64_t>(static_cast<uint16_t>(ctx.rows)) |
        (static_cast<uint64_t>(static_cast<uint8_t>(ctx.channels)) << 16) |
        (static_cast<uint64_t>(static_cast<uint16_t>(b.k0Full)) << 24) |
        (static_cast<uint64_t>(static_cast<uint16_t>(b.k1Full)) << 40) |
        (static_cast<uint64_t>(static_cast<uint8_t>(lerpFlags)) << 56);
    const uint64_t meta2 = static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 8);
    return QscAclStatus(aclrtlaunch_quant_pct_2b(
        shard4 ? 4U : 1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, meta1, meta2,
        ctx.invDenomHi, w0mF, w1mF, static_cast<float>(b.qLoD), static_cast<float>(b.oneMinusQHiD)));
}

inline bool QscTryLaunchTinyPct2B(
    const QscDispatchCtx& ctx, const QscPctBounds& b, int32_t& rc)
{
    if (!ctx.div64 || ctx.channels > 16U || ctx.rows < 64U) {
        return false;
    }
    const uint32_t capM = (ctx.channels == 1U) ? 64U : 32U;
    if ((b.k0b + 1U) > capM || (ctx.rows - b.k1Full) > capM) {
        return false;
    }
    const double w0D = b.pos0D - static_cast<double>(b.k0Full);
    const double rawW1 = static_cast<double>(b.k1b) - b.pos1D;
    const double w1RemD = (rawW1 < 0.0) ? 0.0 : rawW1;
    const uint32_t lerpFlags = ((w0D < 0.5) ? 1U : 0U) | ((w1RemD < 0.5) ? 2U : 0U);
    const float w0mF = static_cast<float>((w0D < 0.5) ? w0D : (1.0 - w0D));
    const float w1mF = static_cast<float>((w1RemD < 0.5) ? w1RemD : (1.0 - w1RemD));
    const bool shard4 = ctx.availCores >= 8 && ctx.channels >= 2U &&
        ctx.total >= 4096ULL && (ctx.total & 2047ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(ctx.q) & 511U) == 0U;
    rc = QscLaunchTinyPct2BDispatch(ctx, b, lerpFlags, w0mF, w1mF, shard4);
    return true;
}

inline int32_t QscLaunchTinyPct(
    const QscDispatchCtx& ctx, uint32_t xAl, uint32_t sAl, uint32_t qAl)
{
    const QscPctBounds b = QscComputePctBounds(ctx.rows, ctx.percentile);
    int32_t rc = ACL_SUCCESS;
    if (QscTryLaunchTinyPct2A(ctx, b, xAl, sAl, qAl, rc)) {
        return rc;
    }
    if (QscTryLaunchTinyPct2B(ctx, b, rc)) {
        return rc;
    }
    QuantPctArgs pargs{};
    pargs.rows = ctx.rows;
    pargs.channels = ctx.channels;
    pargs.qmin = static_cast<int32_t>(ctx.qmin);
    pargs.qmax = static_cast<int32_t>(ctx.qmax);
    pargs.tileC = 64U;
    pargs.numGroups = 1U;
    pargs.invDenomHi = ctx.invDenomHi;
    pargs.denomF = ctx.denomF;
    pargs.qminF = ctx.qminF;
    pargs.qmaxF = ctx.qmaxF;
    pargs.k0Full = b.k0Full;
    pargs.k1Full = b.k1Full;
    pargs.qLoF64Bits = QscDoubleBits(b.qLoD);
    pargs.qHiF64Bits = QscDoubleBits(b.qHiD);
    pargs.pos0FullBits = QscDoubleBits(b.pos0D);
    pargs.pos1FullBits = QscDoubleBits(b.pos1D);
    return QscAclStatus(aclrtlaunch_quant_pct_2c(1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &pargs));
}

inline uint64_t QscPackTinyMeta(const QscDispatchCtx& ctx, bool alXQ, bool alSZ)
{
    const uint32_t cLog2 = QscChannelLog2(ctx.channels);
    const uint64_t burst8 = alXQ ? (ctx.total >> 3) : 0ULL;
    return static_cast<uint64_t>(ctx.rows - 1U) |
        (static_cast<uint64_t>(cLog2) << 13) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) << 16) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 24) |
        ((ctx.mode == 3) ? (1ULL << 32) : 0ULL) |
        (alXQ ? (1ULL << 33) : 0ULL) |
        (alSZ ? (1ULL << 34) : 0ULL) |
        ((burst8 & 0x1FFFULL) << 35);
}

inline int32_t QscLaunchTiny(const QscDispatchCtx& ctx)
{
    const uint32_t xAl = (((reinterpret_cast<uintptr_t>(ctx.x) | (ctx.total << 2)) & 31ULL) == 0ULL) ? 1U : 0U;
    const uint32_t sAl = (((reinterpret_cast<uintptr_t>(ctx.scale) | reinterpret_cast<uintptr_t>(ctx.zp) |
                            (static_cast<uintptr_t>(ctx.channels) << 2)) & 31ULL) == 0ULL) ? 2U : 0U;
    const uint32_t qAl = (((reinterpret_cast<uintptr_t>(ctx.q) | ctx.total) & 31ULL) == 0ULL) ? 4U : 0U;
    if (ctx.mode == 2) {
        return QscLaunchTinyPct(ctx, xAl, sAl, qAl);
    }
    const bool alXQ = (xAl != 0U) && (qAl != 0U) && ((ctx.total & 31ULL) == 0ULL);
    const bool alSZ = (ctx.channels >= 8U) && (sAl != 0U);
    const bool isTinyC1M0 = (ctx.mode == 0 && ctx.channels == 1U && ctx.total <= 64ULL);
    if (!ctx.div64 || (!alXQ && !isTinyC1M0)) {
        QuantArgs args = QscBuildQuantArgs(ctx, 64U, 1U, 1U, 0U);
        return QscAclStatus(aclrtlaunch_quant_tiny_general(
            1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args));
    }
    const uint64_t meta = QscPackTinyMeta(ctx, alXQ, alSZ);
    if (ctx.mode == 1) {
        return QscAclStatus(aclrtlaunch_quant_tiny_asym(
            1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, meta, ctx.invDenomHi));
    }
    if (ctx.mode == 0 && ctx.total <= 128ULL && ctx.channels <= 8U) {
        return QscAclStatus(aclrtlaunch_quant_tiny_m0_small(
            1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, meta, ctx.invDenomHi));
    }
    return QscAclStatus(aclrtlaunch_quant_tiny_sym_fast(
        1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, meta, ctx.invDenomHi));
}

inline int32_t QscLaunchPctLarge(const QscDispatchCtx& ctx)
{
    const double pctD = static_cast<double>(ctx.percentile);
    const double qLoD = (100.0 - pctD) / 100.0;
    const double qHiD = pctD / 100.0;
    uint32_t tileC = (ctx.channels + ctx.maxCores - 1U) / ctx.maxCores;
    if (tileC > 64U) {
        tileC = 64U;
    }
    if (tileC < 1U) {
        tileC = 1U;
    }
    const uint32_t numGroups = (ctx.channels + tileC - 1U) / tileC;
    const uint32_t cores = (numGroups < ctx.maxCores) ? numGroups : ctx.maxCores;
    QuantPctArgs pargs{};
    pargs.rows = ctx.rows;
    pargs.channels = ctx.channels;
    pargs.qmin = static_cast<int32_t>(ctx.qmin);
    pargs.qmax = static_cast<int32_t>(ctx.qmax);
    pargs.tileC = tileC;
    pargs.numGroups = numGroups;
    pargs.invDenomHi = ctx.invDenomHi;
    pargs.denomF = ctx.denomF;
    pargs.qminF = ctx.qminF;
    pargs.qmaxF = ctx.qmaxF;
    pargs.qLoF64Bits = QscDoubleBits(qLoD);
    pargs.qHiF64Bits = QscDoubleBits(qHiD);
    return QscAclStatus(aclrtlaunch_quant_pct_large(
        cores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &pargs));
}

inline bool QscTryLaunchWideSp256(const QscDispatchCtx& ctx, int32_t& rc)
{
    const bool ok = ctx.rows <= 64U && ctx.mode != 1 && (ctx.channels & 255U) == 0U &&
        ctx.channels >= 512U && ctx.channels <= 524288U && ctx.alAll32;
    if (!ok) {
        return false;
    }
    const uint32_t nGroups256 = ctx.channels >> 8;
    if (nGroups256 > ctx.fullCores || nGroups256 < 2U) {
        return false;
    }
    const uint64_t spMeta = static_cast<uint64_t>(ctx.rows) |
        (static_cast<uint64_t>(ctx.channels) << 16) |
        (static_cast<uint64_t>(ctx.mode) << 40) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) << 48) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 56);
    rc = QscAclStatus(aclrtlaunch_quant_wide_sp256_sym(
        nGroups256, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, spMeta, ctx.invDenomHi));
    return true;
}

inline uint64_t QscPackGsModeQ(const QscDispatchCtx& ctx, uint32_t nG, uint32_t nS)
{
    return static_cast<uint64_t>(nG) |
        (static_cast<uint64_t>(nS) << 16) |
        (static_cast<uint64_t>(ctx.mode) << 24) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) << 32) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 40) |
        (static_cast<uint64_t>(ctx.outNcFlag) << 48);
}

inline bool QscZwsBaseElig(const QscDispatchCtx& ctx, uint32_t alignMask, uint32_t minCh)
{
    return ctx.fullCores >= 2U && ctx.mode != 1 && (ctx.channels & alignMask) == 0U &&
        ctx.channels >= minCh && ctx.channels <= 524288U &&
        ctx.total >= (2ULL << 20) && ctx.alAll32;
}

inline uint32_t QscClampSplit(uint32_t fullCores, uint32_t nGroups)
{
    uint32_t nS = (nGroups > 0U) ? (fullCores / nGroups) : 0U;
    return (nS > 20U) ? 20U : nS;
}

inline bool QscTryLaunchMultiZws512(const QscDispatchCtx& ctx, int32_t& rc)
{
    if (!QscZwsBaseElig(ctx, 511U, 1024U)) {
        return false;
    }
    const uint32_t nG5 = ctx.channels >> 9;
    const uint32_t s5 = QscClampSplit(ctx.fullCores, nG5);
    const uint32_t mC5 = nG5 * s5;
    const uint32_t nG2 = ctx.channels >> 8;
    const uint32_t mC2 = nG2 * QscClampSplit(ctx.fullCores, nG2);
    const uint32_t scr5 = (((mC5 << 11) + ctx.channels - 1U) / ctx.channels + 15U) & ~15U;
    const bool okL2 = (ctx.totalRwBytes <= static_cast<uint64_t>(ctx.l2Bytes)) || (mC5 == ctx.fullCores);
    if (!okL2 || s5 < 2U || mC5 <= mC2 || (ctx.rows / s5) < 80U ||
        scr5 > (ctx.rows / s5) || ctx.total < static_cast<uint64_t>(mC5) * 2048ULL + 4096ULL) {
        return false;
    }
    const uint64_t rcPacked = static_cast<uint64_t>(ctx.rows) | (static_cast<uint64_t>(ctx.channels) << 32);
    rc = QscAclStatus(aclrtlaunch_quant_multi_zws512_sym(
        mC5, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q,
        rcPacked, QscPackGsModeQ(ctx, nG5, s5), ctx.qHiF, ctx.qLoDivF));
    return true;
}

inline bool QscTryLaunchMultiZws256(const QscDispatchCtx& ctx, int32_t& rc)
{
    if (!QscZwsBaseElig(ctx, 255U, 512U)) {
        return false;
    }
    const uint32_t nG = ctx.channels >> 8;
    const uint32_t nS = QscClampSplit(ctx.fullCores, nG);
    const uint32_t mCores = nG * nS;
    const uint32_t pairCoresExact = (ctx.channels >> 7) << 1;
    const uint32_t pairCoresRef =
        (pairCoresExact <= ctx.fullCores && ctx.channels < ctx.fullCores * 128U) ? pairCoresExact : 0U;
    const uint32_t scrEnd = (((mCores << 10) + ctx.channels - 1U) / ctx.channels + 31U) & ~31U;
    const bool preferRs20 = (ctx.fullCores <= 24U) && (mCores < ctx.fullCores) &&
        (ctx.channels <= 8192U) && (ctx.rows >= (ctx.fullCores << 2));
    if (preferRs20 || nS < 2U || mCores < pairCoresRef || (ctx.rows / nS) < 160U ||
        scrEnd > (ctx.rows / nS) || ctx.total < static_cast<uint64_t>(mCores) * 1024ULL + 4096ULL) {
        return false;
    }
    const uint64_t rcPacked = static_cast<uint64_t>(ctx.rows) | (static_cast<uint64_t>(ctx.channels) << 32);
    rc = QscAclStatus(aclrtlaunch_quant_multi_zws_sym(
        mCores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q,
        rcPacked, QscPackGsModeQ(ctx, nG, nS), ctx.qHiF, ctx.qLoDivF));
    return true;
}

inline bool QscTryLaunchRowSplit(const QscDispatchCtx& ctx, int32_t& rc)
{
    const bool elig = ctx.fullCores >= 2U && (ctx.channels & 63U) == 0U && ctx.channels >= 64U &&
        ctx.channels <= 8192U && ctx.total >= (1ULL << 20) && ctx.alAll32;
    if (!elig) {
        return false;
    }
    const uint32_t rsCores = (ctx.fullCores > 64U) ? 64U : ctx.fullCores;
    const uint64_t rcPacked = static_cast<uint64_t>(ctx.rows) | (static_cast<uint64_t>(ctx.channels) << 32);
    const uint64_t cfgPacked = static_cast<uint64_t>(ctx.mode) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmin))) << 8) |
        (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(ctx.qmax))) << 16) |
        (static_cast<uint64_t>(ctx.outNcFlag) << 24);
    const bool symCond = ctx.mode != 1 &&
        (ctx.totalRwBytes > static_cast<uint64_t>(ctx.l2Bytes) ||
         (ctx.fullCores <= 24U && ctx.total >= (2ULL << 20))) &&
        ctx.rows >= (rsCores << 2);
    if (symCond) {
        rc = QscAclStatus(aclrtlaunch_quant_rowsplit_sym(
            rsCores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q,
            rcPacked, cfgPacked, ctx.qHiF, ctx.qLoDivF));
        return true;
    }
    if (ctx.mode == 1 && ctx.rows >= (rsCores << 3)) {
        rc = QscAclStatus(aclrtlaunch_quant_rowsplit_asym(
            rsCores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q,
            rcPacked, cfgPacked, ctx.qHiF, ctx.qLoDivF));
        return true;
    }
    return false;
}

inline uint32_t QscChooseWideTileC(const QscDispatchCtx& ctx)
{
    const bool use128 = ctx.mode != 1 && ctx.channels >= 128U &&
        ((ctx.rows <= 64U && ctx.channels >= ctx.maxCores * 64U) ||
         (ctx.rows > 128U && (ctx.channels & 127U) == 0U && ctx.channels >= ctx.wave1Cap * 128U));
    if (use128) {
        return 128U;
    }
    if ((ctx.channels < 1024U || (ctx.channels & 63U) != 0U) && ctx.channels < ctx.maxCores * 64U) {
        const uint32_t ideal = (ctx.channels + ctx.maxCores - 1U) / ctx.maxCores;
        uint32_t tileC = (ideal + 7U) & ~7U;
        if (tileC < 8U) {
            tileC = 8U;
        }
        return (tileC > 64U) ? 64U : tileC;
    }
    return 64U;
}

inline int32_t QscLaunchWideFallback(const QscDispatchCtx& ctx)
{
    if (ctx.rows > 128U && ctx.mode != 1 && (ctx.channels & 127U) == 0U && ctx.channels >= 256U) {
        const uint32_t nGroups128 = ctx.channels >> 7;
        if (nGroups128 >= 2U && nGroups128 <= ctx.wave1Cap) {
            QuantArgs args = QscBuildQuantArgs(
                ctx, 128U, static_cast<uint16_t>(nGroups128), 1U, ctx.outNcFlag);
            return QscAclStatus(aclrtlaunch_quant_wide_db_sym(
                nGroups128, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args));
        }
    }
    const uint32_t rawTileC = QscChooseWideTileC(ctx);
    const uint32_t tileC = (rawTileC > 0U) ? rawTileC : 1U;
    const uint32_t numGroups = (ctx.channels + tileC - 1U) / tileC;
    uint32_t cores = (numGroups < ctx.maxCores) ? numGroups : ctx.maxCores;
    cores = (cores < 1U) ? 1U : cores;
    if (ctx.total < (2ULL << 20) && numGroups > cores && cores > 1U) {
        const uint32_t maxPerCore = (numGroups + cores - 1U) / cores;
        if (maxPerCore > 0U) {
            cores = (numGroups + maxPerCore - 1U) / maxPerCore;
        }
    }
    QuantArgs args = QscBuildQuantArgs(
        ctx, static_cast<uint16_t>(tileC), static_cast<uint16_t>(numGroups), 1U, ctx.outNcFlag);
    if (ctx.rows <= 128U) {
        return (ctx.mode == 1)
            ? QscAclStatus(aclrtlaunch_quant_wide_sp_asym(cores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args))
            : QscAclStatus(aclrtlaunch_quant_wide_sp_sym(cores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args));
    }
    return (ctx.mode == 1)
        ? QscAclStatus(aclrtlaunch_quant_wide_db_asym(cores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args))
        : QscAclStatus(aclrtlaunch_quant_wide_db_sym(cores, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args));
}

}  // namespace

extern "C" int32_t aclnnQuantScaleCalib(
    void* x, void* scale, void* zp, void* q,
    int64_t rowsIn, int64_t channelsIn,
    int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    int64_t availableCoreNum, void* stream)
{
    if (!QscValidateArgs(x, scale, zp, q, rowsIn, channelsIn, mode, qmin, qmax,
                         percentile, availableCoreNum, stream)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    QscDispatchCtx ctx = QscInitCtx(
        x, scale, zp, q, rowsIn, channelsIn, mode, qmin, qmax, percentile, availableCoreNum, stream);
    if (ctx.channels <= 64U && ctx.total <= 8192ULL) {
        return QscLaunchTiny(ctx);
    }
    QscInitLargeCtx(ctx);
    if (ctx.mode == 2) {
        return QscLaunchPctLarge(ctx);
    }
    if (ctx.rows > 128U && ctx.channels <= 32U && (64U % ctx.channels) == 0U) {
        QuantArgs args = QscBuildQuantArgs(
            ctx, static_cast<uint16_t>(ctx.channels), 1U, static_cast<uint16_t>(64U / ctx.channels), 0U);
        return QscAclStatus(aclrtlaunch_quant_smallc_stream(
            1U, ctx.stream, ctx.x, ctx.scale, ctx.zp, ctx.q, &args));
    }
    int32_t rc = ACL_SUCCESS;
    if (QscTryLaunchWideSp256(ctx, rc) || QscTryLaunchMultiZws512(ctx, rc) ||
        QscTryLaunchMultiZws256(ctx, rc) || QscTryLaunchRowSplit(ctx, rc)) {
        return rc;
    }
    return QscLaunchWideFallback(ctx);
}
