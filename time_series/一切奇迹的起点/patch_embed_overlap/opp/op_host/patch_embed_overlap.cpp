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
#include <cstring>

#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(PatchEmbedOverlapTilingData)
TILING_DATA_FIELD_DEF(uint32_t, routeId);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(int64_t, rows);
TILING_DATA_FIELD_DEF(int64_t, seqLen);
TILING_DATA_FIELD_DEF(int64_t, patchLen);
TILING_DATA_FIELD_DEF(int64_t, stride);
TILING_DATA_FIELD_DEF(int64_t, numP);
TILING_DATA_FIELD_DEF(int32_t, padMode);
TILING_DATA_FIELD_DEF(uint64_t, geom);
TILING_DATA_FIELD_DEF(uint64_t, cfg);
TILING_DATA_FIELD_DEF(uint64_t, bmLo);
TILING_DATA_FIELD_DEF(uint64_t, bmHi);
TILING_DATA_FIELD_DEF(uint64_t, pLd);
TILING_DATA_FIELD_DEF(uint64_t, pCtrl);
TILING_DATA_FIELD_DEF(uint64_t, sched);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PatchEmbedOverlap, PatchEmbedOverlapTilingData)

}

namespace qiji_pe_opp {

namespace {

constexpr uint32_t kOppCopyTiny = 1u;
constexpr uint32_t kOppPadTiny = 2u;
constexpr uint32_t kOppGatherMicro = 3u;
constexpr uint32_t kOppGatherSmall = 4u;
constexpr uint32_t kOppCopyQuad4 = 5u;
constexpr uint32_t kOppRingCyc = 6u;
constexpr uint32_t kOppBal2w = 7u;
constexpr uint32_t kOppPhaseVred = 8u;
constexpr uint32_t kOppFallback = 9u;

struct OppPeGeomSpec {
    int64_t nRows;
    int64_t lenL;
    int64_t lenD;
    int64_t stepS;
    int64_t cntP;
    int64_t rowWords;
    int64_t totalZWords;
    int64_t maskLen;
    int64_t totalZBytes;
    int64_t totalIoBytes;
    int32_t lastPad;
};

int64_t OppGcd(int64_t xVal, int64_t yVal)
{
    while (yVal != 0) {
        int64_t rem = xVal % yVal;
        xVal = yVal;
        yVal = rem;
    }
    return (xVal > 0) ? xVal : 1;
}

uint64_t OppEncodeGeom(const OppPeGeomSpec &sp)
{
    uint64_t w0 = static_cast<uint64_t>(sp.stepS & 0xFFFFLL);
    uint64_t w1 = static_cast<uint64_t>(sp.lenD & 0xFFFFLL) << 16;
    uint64_t w2 = static_cast<uint64_t>(sp.cntP & 0xFFFFLL) << 32;
    uint64_t w3 = static_cast<uint64_t>(sp.lenL & 0xFFFFLL) << 48;
    return w0 | w1 | w2 | w3;
}

void OppMakePhaseMask(int64_t patchD, int64_t span, int64_t count, uint64_t &loOut, uint64_t &hiOut)
{
    __uint128_t maskAcc = 0;
    __uint128_t ones = (patchD >= 128) ? ~static_cast<__uint128_t>(0)
                                       : ((static_cast<__uint128_t>(1) << patchD) - 1);
    for (int64_t idx = 0; idx < count; ++idx) {
        int64_t pos = idx * span;
        if (pos < 128) {
            maskAcc |= (ones << pos);
        }
    }
    loOut = static_cast<uint64_t>(maskAcc);
    hiOut = static_cast<uint64_t>(maskAcc >> 64);
}

bool OppReadPadAttr(const char *padText, int32_t &lastFlag)
{
    if (padText == nullptr) {
        return false;
    }
    if (std::strcmp(padText, "zero") == 0) {
        lastFlag = 0;
        return true;
    }
    if (std::strcmp(padText, "last") == 0) {
        lastFlag = 1;
        return true;
    }
    return false;
}

bool OppBuildGeomSpec(
    int64_t dimB, int64_t dimC, int64_t lenL,
    int64_t lenD, int64_t stepS, int32_t lastFlag, OppPeGeomSpec &sp)
{
    if (dimB <= 0 || dimC <= 0 || lenL <= 0 || lenD <= 0 || stepS <= 0) {
        return false;
    }
    if (__builtin_mul_overflow(dimB, dimC, &sp.nRows)) {
        return false;
    }
    sp.lenL = lenL;
    sp.lenD = lenD;
    sp.stepS = stepS;
    sp.lastPad = lastFlag;
    if (lenL < lenD) {
        sp.cntP = 1;
        sp.rowWords = lenD;
    } else {
        if (stepS == 0) {
            return false;
        }
        sp.cntP = (lenL - lenD) / stepS + 1;
        if (__builtin_mul_overflow(sp.cntP, lenD, &sp.rowWords)) {
            return false;
        }
    }
    int64_t sumIo = 0;
    int64_t dataIo = 0;
    bool ovfA = __builtin_mul_overflow(sp.nRows, sp.rowWords, &sp.totalZWords) ||
        __builtin_mul_overflow(sp.nRows, sp.cntP, &sp.maskLen);
    bool ovfB = __builtin_mul_overflow(sp.totalZWords, static_cast<int64_t>(4), &sp.totalZBytes) ||
        __builtin_mul_overflow(sp.nRows, lenL + sp.rowWords, &sumIo) ||
        __builtin_mul_overflow(sumIo, static_cast<int64_t>(4), &dataIo);
    if (ovfA || ovfB) {
        return false;
    }
    sp.totalIoBytes = dataIo + sp.maskLen;
    return true;
}

void OppResetTiling(const OppPeGeomSpec &sp, optiling::PatchEmbedOverlapTilingData &td)
{
    td.set_routeId(kOppFallback);
    td.set_blockDim(1u);
    td.set_rows(sp.nRows);
    td.set_seqLen(sp.lenL);
    td.set_patchLen(sp.lenD);
    td.set_stride(sp.stepS);
    td.set_numP(sp.cntP);
    td.set_padMode(sp.lastPad);
    td.set_geom(0ULL);
    td.set_cfg(0ULL);
    td.set_bmLo(0ULL);
    td.set_bmHi(0ULL);
    td.set_pLd(0ULL);
    td.set_pCtrl(0ULL);
    td.set_sched(0ULL);
}

void OppFillShortPadRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (sp.nRows == 1 && sp.lenD <= 64) {
        uint64_t desc = static_cast<uint64_t>(sp.lastPad & 1) |
            (static_cast<uint64_t>(sp.lenL & 0xFFFFLL) << 4) |
            (static_cast<uint64_t>(sp.lenD & 0xFFFFLL) << 20);
        td.set_routeId(kOppPadTiny);
        td.set_blockDim(1u);
        td.set_cfg(desc);
        return;
    }
    int64_t workers = (sp.nRows < aivCap) ? sp.nRows : aivCap;
    if (workers < 1) {
        workers = 1;
    }
    td.set_routeId(kOppFallback);
    td.set_blockDim(static_cast<uint32_t>(workers));
    td.set_bmLo(static_cast<uint64_t>(sp.nRows));
    td.set_pLd(static_cast<uint64_t>(static_cast<uint32_t>(sp.lenL)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(sp.lenD)) << 32));
    td.set_pCtrl(1ULL |
        (static_cast<uint64_t>(sp.stepS & 0xFFFFFFLL) << 24) |
        (static_cast<uint64_t>(workers & 0xFFFLL) << 48) |
        (1ULL << 60) |
        (static_cast<uint64_t>(sp.lastPad & 1) << 62));
    td.set_sched(static_cast<uint64_t>(sp.nRows / workers) |
        (static_cast<uint64_t>(sp.nRows % workers) << 32));
}

bool OppFillCopyRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (sp.lenD <= 0 || sp.stepS != sp.lenD || (sp.lenL % sp.lenD) != 0) {
        return false;
    }
    int64_t nBlk32 = sp.totalZWords >> 3;
    bool smallMask = ((sp.totalZWords & 7) == 0) && (sp.maskLen > 0) && (sp.maskLen <= 256);
    if (smallMask && sp.totalZWords <= 2048) {
        td.set_routeId(kOppCopyTiny);
        td.set_blockDim(1u);
        td.set_cfg(static_cast<uint64_t>(nBlk32 & 0xFFFFLL) |
            (static_cast<uint64_t>(sp.maskLen & 0xFFFFLL) << 16));
        return true;
    }
    if (smallMask && sp.totalZWords <= 16384 && aivCap >= 4 && nBlk32 >= 16) {
        int64_t qW = 4;
        td.set_routeId(kOppCopyQuad4);
        td.set_blockDim(4u);
        td.set_cfg(static_cast<uint64_t>(qW & 0xFFLL) |
            (static_cast<uint64_t>((nBlk32 / qW) & 0xFFFFLL) << 8) |
            (static_cast<uint64_t>((nBlk32 % qW) & 0xFFLL) << 24) |
            (static_cast<uint64_t>(sp.maskLen & 0xFFFFLL) << 32));
        return true;
    }
    int64_t workers = aivCap;
    if (nBlk32 > 0 && workers > nBlk32) {
        workers = nBlk32;
    }
    if (workers < 1) {
        workers = 1;
    }
    td.set_routeId(kOppFallback);
    td.set_blockDim(static_cast<uint32_t>(workers));
    td.set_bmLo(static_cast<uint64_t>(sp.totalZWords));
    td.set_pLd(static_cast<uint64_t>(sp.maskLen));
    td.set_pCtrl((static_cast<uint64_t>(workers & 0xFFFLL) << 48) | (2ULL << 60));
    td.set_sched(static_cast<uint64_t>((nBlk32 / workers) & 0xFFFFFFFFLL) |
        (static_cast<uint64_t>((nBlk32 % workers) & 0xFFFFFFFFLL) << 32));
    return true;
}

int64_t OppSafeDivI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

int64_t OppSafeModI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num % den;
}

bool OppFillBalRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (aivCap <= 0 || sp.totalIoBytes > 8388608LL || sp.nRows >= aivCap * 4) {
        return false;
    }
    if (sp.cntP < 16 || sp.maskLen > 0xFFFFFFFLL) {
        return false;
    }
    int64_t gcdVal = OppGcd(sp.lenD * 4, 512);
    if (gcdVal <= 0) {
        return false;
    }
    int64_t unitP = OppSafeDivI64(512, gcdVal);
    if (unitP <= 0 || unitP > 4095 || OppSafeModI64(sp.maskLen, unitP) != 0) {
        return false;
    }
    int64_t unitsAll = OppSafeDivI64(sp.maskLen, unitP);
    if (unitsAll < aivCap * 2) {
        return false;
    }
    int64_t peakU = OppSafeDivI64(unitsAll + aivCap - 1, aivCap);
    int64_t halfWaveP = ((peakU + 1) >> 1) * unitP;
    int64_t needIn = halfWaveP * sp.stepS + 4 * sp.lenD + 32;
    int64_t needOut = halfWaveP * sp.lenD;
    if (halfWaveP > 2 * sp.cntP || halfWaveP > 2040 || needIn > 4096 || needOut > 8192) {
        return false;
    }
    int64_t qU = OppSafeDivI64(unitsAll, aivCap);
    int64_t rU = OppSafeModI64(unitsAll, aivCap);
    uint32_t invP = static_cast<uint32_t>((1ULL << 32) / static_cast<uint64_t>(sp.cntP)) + 1u;
    td.set_routeId(kOppBal2w);
    td.set_blockDim(static_cast<uint32_t>(aivCap));
    td.set_geom(OppEncodeGeom(sp));
    td.set_sched(static_cast<uint64_t>(aivCap & 0xFFLL) |
        (static_cast<uint64_t>(unitP & 0xFFFLL) << 8) |
        (static_cast<uint64_t>(rU & 0xFFFLL) << 20) |
        (static_cast<uint64_t>(qU & 0xFFFFFLL) << 32));
    td.set_cfg(static_cast<uint64_t>(sp.maskLen & 0xFFFFFFFFLL) |
        (static_cast<uint64_t>(invP) << 32));
    return true;
}

int64_t OppSearchRingGroup(const OppPeGeomSpec &sp, int64_t aivCap, int64_t slots)
{
    int64_t dIn = slots * sp.lenL;
    int64_t dOut = slots * sp.rowWords;
    if (dIn <= 0 || dOut <= 0) {
        return 0;
    }
    int64_t grp = (slots == 4 && sp.nRows >= aivCap * 16) ? 8 : 255;
    int64_t limIn = 48000 / dIn;
    int64_t limOut = 48000 / dOut;
    if (limIn < grp) {
        grp = limIn;
    }
    if (limOut < grp) {
        grp = limOut;
    }
    while (grp >= 1) {
        int64_t outSpan = (((grp * sp.rowWords * 4) + 31) & ~31LL) + 64;
        int64_t inSpan = (((grp * sp.lenL * 4) + 31) & ~31LL) + 64;
        int64_t ubUsed = (((slots * outSpan) + 63) & ~63LL) + slots * inSpan;
        if (ubUsed <= 195584 && outSpan >= 128) {
            return grp;
        }
        --grp;
    }
    return 0;
}

bool OppFillRingRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (aivCap == 0 || aivCap < 0 || (sp.lenL >> 3) > 255 || (sp.rowWords >> 3) > 255) {
        return false;
    }
    int64_t bestNs = 0;
    int64_t bestG = 0;
    int64_t bestAh = 1;
    for (int64_t slots = 4; slots >= 2; slots -= 2) {
        int64_t grp = OppSearchRingGroup(sp, aivCap, slots);
        int64_t strideW = aivCap * grp;
        if (grp >= 1 && strideW > 0 && aivCap != 0) {
            int64_t fullW = sp.nRows / strideW;
            int64_t tailRows = sp.nRows - fullW * strideW;
            if (fullW <= 0xFFFFFLL && (tailRows / aivCap) <= 255) {
                bestNs = slots;
                bestG = grp;
                bestAh = (slots == 4) ? 3 : 1;
                break;
            }
        }
    }
    if (bestNs < 2 || bestG < 1 || aivCap == 0) {
        return false;
    }
    int64_t fullW = sp.nRows / (aivCap * bestG);
    int64_t tailRows = sp.nRows - fullW * aivCap * bestG;
    int64_t tailQ = (aivCap == 0) ? 0 : (tailRows / aivCap);
    int64_t tailR = (aivCap == 0) ? 0 : (tailRows % aivCap);
    td.set_routeId(kOppRingCyc);
    td.set_blockDim(static_cast<uint32_t>(aivCap));
    td.set_geom(OppEncodeGeom(sp));
    td.set_cfg(static_cast<uint64_t>(aivCap & 0xFFLL) |
        (static_cast<uint64_t>(bestG & 0xFFFLL) << 8) |
        (static_cast<uint64_t>(bestNs & 0xFLL) << 20) |
        (static_cast<uint64_t>(bestAh & 0xFLL) << 24) |
        (static_cast<uint64_t>(fullW & 0xFFFFFLL) << 28) |
        (static_cast<uint64_t>(tailQ & 0xFFLL) << 48) |
        (static_cast<uint64_t>(tailR & 0xFFLL) << 56));
    return true;
}

bool OppFillAligned8Route(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (((sp.lenL | sp.lenD | sp.stepS) & 7) != 0) {
        return false;
    }
    if ((sp.lenD >> 3) > 31 || (sp.stepS >> 3) > 31) {
        return false;
    }
    if (sp.lenL > 8192 || sp.rowWords > 16384) {
        return false;
    }
    if (OppFillBalRoute(sp, aivCap, td)) {
        return true;
    }
    return OppFillRingRoute(sp, aivCap, td);
}

bool OppFillGatherRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    if (sp.nRows > 4095 || sp.maskLen > 256 || sp.totalZBytes > 12288) {
        return false;
    }
    if (sp.lenL > 8191 || sp.cntP > 8191 || sp.lenD > 1023 || sp.stepS > 1023) {
        return false;
    }
    if ((sp.lenD & 1) != 0) {
        return false;
    }
    uint64_t packed = static_cast<uint64_t>(sp.stepS & 0x3FFLL) |
        (static_cast<uint64_t>(sp.lenD & 0x3FFLL) << 10) |
        (static_cast<uint64_t>(sp.cntP & 0x1FFFLL) << 20) |
        (static_cast<uint64_t>(sp.lenL & 0x1FFFLL) << 33) |
        (static_cast<uint64_t>(sp.nRows & 0xFFFLL) << 46);
    if (sp.totalZWords <= 64 && sp.nRows * sp.lenL <= 1024) {
        td.set_routeId(kOppGatherMicro);
        td.set_blockDim(1u);
        td.set_cfg(packed);
        return true;
    }
    int64_t halfRows = (sp.nRows + 1) >> 1;
    if (aivCap >= 2 && (sp.rowWords & 7) == 0 && halfRows * sp.lenL <= 4096 && halfRows * sp.rowWords <= 4096) {
        td.set_routeId(kOppGatherSmall);
        td.set_blockDim(2u);
        td.set_cfg(packed);
        return true;
    }
    return false;
}

bool OppCheckPhaseBudget(
    const OppPeGeomSpec &sp, int64_t pPh, int64_t rCh, int64_t &r0Cap)
{
    r0Cap = (rCh + 1) >> 1;
    if (rCh <= 0 || rCh > 32767 || pPh > 255) {
        return false;
    }
    if (r0Cap * sp.lenL > 6144 || r0Cap * pPh * sp.lenD > 5120) {
        return false;
    }
    if (r0Cap * sp.rowWords > 8192 || r0Cap * pPh > 2040) {
        return false;
    }
    return true;
}

struct OppPhaseLayout {
    int64_t phases;
    int64_t pPerPh;
    int64_t workers;
    int64_t chunk;
};

bool OppIsPhaseEligible(const OppPeGeomSpec &sp, int64_t &phases)
{
    if ((sp.lenD & 7) != 0 || sp.stepS >= sp.lenD || sp.lenL > 128) {
        return false;
    }
    if (sp.nRows > 0xFFFFFFLL || sp.maskLen > 0xFFFFFFFFLL || sp.stepS <= 0) {
        return false;
    }
    phases = (sp.lenD + sp.stepS - 1) / sp.stepS;
    if (phases < 2 || phases > 3 || (sp.cntP % phases) != 0) {
        return false;
    }
    return (phases * (sp.lenD >> 3)) <= 31 && sp.stepS * (phases - 1) < 64;
}

bool OppCalcPhaseLayout(const OppPeGeomSpec &sp, int64_t aivCap, OppPhaseLayout &lay)
{
    int64_t phases = 0;
    if (!OppIsPhaseEligible(sp, phases)) {
        return false;
    }
    int64_t workers = (sp.totalIoBytes <= 524288LL && aivCap >= 10) ? 10 : aivCap;
    if (workers <= 0) {
        return false;
    }
    int64_t gAlign = OppGcd(sp.rowWords * 4, 512);
    int64_t rowAlign = (gAlign > 0) ? (512 / gAlign) : 1;
    int64_t chunk = (sp.nRows + workers - 1) / workers;
    if (rowAlign > 0 && rowAlign <= 64) {
        int64_t rounded = ((chunk + rowAlign - 1) / rowAlign) * rowAlign;
        if (rounded <= chunk + rowAlign) {
            chunk = rounded;
        }
    }
    lay.phases = phases;
    lay.pPerPh = sp.cntP / phases;
    lay.workers = workers;
    lay.chunk = chunk;
    return true;
}

bool OppFillPhaseRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    OppPhaseLayout lay{};
    if (!OppCalcPhaseLayout(sp, aivCap, lay)) {
        return false;
    }
    int64_t r0Cap = 0;
    if (!OppCheckPhaseBudget(sp, lay.pPerPh, lay.chunk, r0Cap)) {
        return false;
    }
    int64_t usedW = (sp.nRows + lay.chunk - 1) / lay.chunk;
    int64_t workers = (usedW < lay.workers) ? usedW : lay.workers;
    int64_t lastRows = sp.nRows - (workers - 1) * lay.chunk;
    int64_t tailFlag = (workers >= 2 && (lay.chunk - lastRows) >= 2 && sp.maskLen <= 13312) ? 1 : 0;
    uint64_t loMask = 0ULL;
    uint64_t hiMask = 0ULL;
    OppMakePhaseMask(sp.lenD, lay.phases * sp.stepS, lay.pPerPh, loMask, hiMask);
    td.set_routeId(kOppPhaseVred);
    td.set_blockDim(static_cast<uint32_t>(workers));
    td.set_geom(OppEncodeGeom(sp));
    td.set_bmLo(loMask);
    td.set_bmHi(hiMask);
    td.set_cfg(static_cast<uint64_t>(tailFlag & 1LL) |
        (static_cast<uint64_t>(workers & 0x7FLL) << 1) |
        (static_cast<uint64_t>(sp.nRows & 0xFFFFFFLL) << 8) |
        (static_cast<uint64_t>(lay.chunk & 0x7FFFLL) << 32) |
        (static_cast<uint64_t>(lay.pPerPh & 0xFFLL) << 47) |
        (static_cast<uint64_t>(lay.phases & 0x3LL) << 55));
    return true;
}

void OppFillFallbackRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    int64_t workers = (sp.nRows < aivCap) ? sp.nRows : aivCap;
    if (workers < 1) {
        workers = 1;
    }
    td.set_routeId(kOppFallback);
    td.set_blockDim(static_cast<uint32_t>(workers));
    td.set_bmLo(static_cast<uint64_t>(sp.nRows));
    td.set_pLd(static_cast<uint64_t>(static_cast<uint32_t>(sp.lenL)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(sp.lenD)) << 32));
    td.set_pCtrl(static_cast<uint64_t>(sp.cntP & 0xFFFFFFLL) |
        (static_cast<uint64_t>(sp.stepS & 0xFFFFFFLL) << 24) |
        (static_cast<uint64_t>(workers & 0xFFFLL) << 48));
    td.set_sched(static_cast<uint64_t>(sp.nRows / workers) |
        (static_cast<uint64_t>(sp.nRows % workers) << 32));
}

void OppSelectRoute(
    const OppPeGeomSpec &sp, int64_t aivCap, optiling::PatchEmbedOverlapTilingData &td)
{
    OppResetTiling(sp, td);
    if (sp.lenL < sp.lenD) {
        OppFillShortPadRoute(sp, aivCap, td);
        return;
    }
    if (OppFillCopyRoute(sp, aivCap, td) || OppFillAligned8Route(sp, aivCap, td)) {
        return;
    }
    if (OppFillGatherRoute(sp, aivCap, td) || OppFillPhaseRoute(sp, aivCap, td)) {
        return;
    }
    OppFillFallbackRoute(sp, aivCap, td);
}

}

ge::graphStatus InferShapePatchEmbedOverlap(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    gert::Shape *maskShape = context->GetOutputShape(1);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (xShape == nullptr || zShape == nullptr || maskShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t *patchLenPtr = attrs->GetInt(0);
    const int64_t *stridePtr = attrs->GetInt(1);
    if (patchLenPtr == nullptr || stridePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t dimB = xShape->GetDim(0);
    int64_t dimC = xShape->GetDim(1);
    int64_t lenL = xShape->GetDim(2);
    int64_t lenD = *patchLenPtr;
    int64_t stepS = *stridePtr;
    if (dimB <= 0 || dimC <= 0 || lenL <= 0 || lenD <= 0 || stepS <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t cntP = (lenL < lenD) ? 1 : ((lenL - lenD) / stepS + 1);
    zShape->SetDimNum(4);
    zShape->SetDim(0, dimB);
    zShape->SetDim(1, dimC);
    zShape->SetDim(2, cntP);
    zShape->SetDim(3, lenD);
    maskShape->SetDimNum(3);
    maskShape->SetDim(0, dimB);
    maskShape->SetDim(1, dimC);
    maskShape->SetDim(2, cntP);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypePatchEmbedOverlap(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPatchEmbedOverlap(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &xShape = context->GetInputShape(0)->GetStorageShape();
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *patchLenPtr = attrs->GetInt(0);
    const int64_t *stridePtr = attrs->GetInt(1);
    int32_t lastFlag = 0;
    if (xShape.GetDimNum() != 3 || patchLenPtr == nullptr || stridePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!OppReadPadAttr(attrs->GetStr(2), lastFlag)) {
        return ge::GRAPH_FAILED;
    }
    OppPeGeomSpec sp{};
    if (!OppBuildGeomSpec(
            xShape.GetDim(0), xShape.GetDim(1), xShape.GetDim(2),
            *patchLenPtr, *stridePtr, lastFlag, sp)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    int64_t coreAiv = static_cast<int64_t>(platform.GetCoreNumAiv());
    int64_t aivCap = (coreAiv > 20) ? 20 : ((coreAiv > 0) ? coreAiv : 1);
    optiling::PatchEmbedOverlapTilingData td;
    OppSelectRoute(sp, aivCap, td);
    context->SetBlockDim(td.get_blockDim());
    td.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(td.GetDataSize());
    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}

#define QIJI_PE_OPP_MODE
#include "patch_embed_overlap_def.h"
