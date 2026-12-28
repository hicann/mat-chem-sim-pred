/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RevinNormTilingData)
TILING_DATA_FIELD_DEF(uint32_t, routeId);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, seqLen);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, affineFlag);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(uint64_t, packLo);
TILING_DATA_FIELD_DEF(uint64_t, packHi);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RevinNorm, RevinNormTilingData)

}

namespace qiji_rn_opp {

struct RnOppSpec {
    int64_t dimB;
    int64_t dimL;
    int64_t dimC;
    int64_t elemTotal;
    int64_t bcCount;
    int64_t byteSize;
    int64_t coreAvail;
    int64_t dieLimit;
    float epsVal;
    bool useAffine;
    uint32_t affBit;
};

struct RnOppDecision {
    uint32_t route;
    uint32_t blocks;
    uint64_t loWord;
    uint64_t hiWord;
};

union RnOppFloatBits {
    uint32_t raw;
    float fp;
};

inline uint32_t RnOppCastBits(float val)
{
    RnOppFloatBits cvt;
    cvt.fp = val;
    return cvt.raw;
}

inline bool RnOppPow2Within(int64_t x, int64_t low, int64_t high)
{
    return (x >= low) && (x <= high) && ((x & (x - 1)) == 0);
}

inline bool RnOppPickSmall(const RnOppSpec& sp, RnOppDecision& dec)
{
    uint64_t b16 = static_cast<uint64_t>(sp.dimB) & 0xFFFFULL;
    uint64_t l16 = static_cast<uint64_t>(sp.dimL) & 0xFFFFULL;
    uint64_t c16 = static_cast<uint64_t>(sp.dimC) & 0xFFFFULL;
    if (!sp.useAffine && sp.dimL >= 2 && sp.dimL <= 3 && sp.bcCount <= 8) {
        if (sp.elemTotal <= 64) {
            dec.route = 2u;
            dec.blocks = 1u;
            dec.loWord = b16 | (l16 << 16) | (c16 << 32);
            return true;
        }
    }
    bool matchC2 = !sp.useAffine && (sp.dimC == 2) && RnOppPow2Within(sp.dimL, 8, 64);
    if (matchC2 && sp.dimB <= 8 && sp.elemTotal <= 512 && (sp.dimL > 8 || sp.dimB <= 4)) {
        dec.route = 3u;
        dec.blocks = 1u;
        dec.loWord = b16 | (l16 << 16);
        return true;
    }
    if (sp.elemTotal <= 512 && sp.bcCount <= 128 && sp.dimC <= 64) {
        dec.route = 4u;
        dec.blocks = 1u;
        dec.loWord = b16 | (l16 << 16) | (c16 << 32) | (static_cast<uint64_t>(sp.affBit) << 48);
        return true;
    }
    return false;
}

inline bool RnOppPickShortL3(const RnOppSpec& sp, RnOppDecision& dec)
{
    if (sp.useAffine || sp.dimL != 3 || sp.dimC != 2 || sp.dimB < 256) {
        return false;
    }
    if ((sp.dimB & 15) != 0) {
        return false;
    }
    int64_t grp = sp.dimB >> 4;
    int64_t nw = (grp < sp.dieLimit) ? grp : sp.dieLimit;
    if (nw <= 0) {
        return false;
    }
    int64_t q = grp / nw;
    int64_t r = grp % nw;
    if (((q + ((r > 0) ? 1 : 0)) << 4) > 256) {
        return false;
    }
    dec.route = 5u;
    dec.blocks = static_cast<uint32_t>(nw);
    dec.loWord = (static_cast<uint64_t>(nw) & 0xFFFFULL)
        | ((static_cast<uint64_t>(q) & 0xFFFFULL) << 16)
        | ((static_cast<uint64_t>(r) & 0xFFFFULL) << 32);
    return true;
}

inline bool RnOppPickBatchC4(const RnOppSpec& sp, RnOppDecision& dec)
{
    if (sp.dimC != 4 || sp.dimB < 4 || (sp.dimB & 3) != 0 || (sp.dimB >> 1) > sp.dieLimit) {
        return false;
    }
    int64_t perB = 0;
    if (__builtin_mul_overflow(sp.dimL, static_cast<int64_t>(4), &perB)) {
        return false;
    }
    if (perB < 128 || perB > 4096 || (perB & 63) != 0) {
        return false;
    }
    dec.route = 6u;
    dec.blocks = static_cast<uint32_t>(sp.dimB >> 1);
    dec.loWord = (static_cast<uint64_t>(sp.dimB) & 0xFFFFULL)
        | ((static_cast<uint64_t>(sp.dimL) & 0xFFFFULL) << 16)
        | (static_cast<uint64_t>(sp.affBit) << 48);
    return true;
}

inline bool RnOppPickC1Rows(const RnOppSpec& sp, int64_t workerCap, RnOppDecision& dec)
{
    if (sp.dimC != 1 || sp.dimL != 512 || sp.dimB < 16 || (sp.dimB & 15) != 0) {
        return false;
    }
    int64_t blk16 = sp.dimB >> 4;
    int64_t nw = (blk16 < workerCap) ? blk16 : workerCap;
    if (nw <= 0 || (((blk16 + nw - 1) / nw) << 4) > 256) {
        return false;
    }
    dec.route = 7u;
    dec.blocks = static_cast<uint32_t>(nw);
    dec.loWord = static_cast<uint64_t>(static_cast<uint32_t>(sp.dimB))
        | (static_cast<uint64_t>(nw) << 32)
        | (static_cast<uint64_t>(sp.affBit) << 40);
    return true;
}

inline bool RnOppPickLongC64(const RnOppSpec& sp, int64_t workerCap, RnOppDecision& dec)
{
    if (sp.dimC != 64 || sp.dimB < 1 || sp.dimB > 8 || sp.dimL < 512) {
        return false;
    }
    int64_t st = workerCap / sp.dimB;
    if (st > 16) {
        st = 16;
    }
    if (st < 2) {
        return false;
    }
    int64_t loR = sp.dimL / st;
    int64_t hiR = (sp.dimL + st - 1) / st;
    int64_t tmpWords = 0;
    if (__builtin_mul_overflow(sp.dimB * st, static_cast<int64_t>(128), &tmpWords)) {
        return false;
    }
    if (loR < 128 || hiR > 416 || tmpWords > ((hiR >> 2) * 64)) {
        return false;
    }
    dec.route = 8u;
    dec.blocks = static_cast<uint32_t>(sp.dimB * st);
    dec.loWord = (static_cast<uint64_t>(sp.dimB) & 0xFFFFULL)
        | ((static_cast<uint64_t>(sp.dimL) & 0xFFFFULL) << 16)
        | (static_cast<uint64_t>(st) << 32)
        | (static_cast<uint64_t>(sp.affBit) << 40);
    return true;
}

inline bool RnOppPickSpecialized(const RnOppSpec& sp, RnOppDecision& dec)
{
    bool midBand = (sp.byteSize >= (1LL << 20)) && (sp.byteSize <= (16LL << 20));
    int64_t workerCap = midBand ? sp.dieLimit : ((sp.coreAvail > 40) ? 40 : sp.coreAvail);
    if (RnOppPickSmall(sp, dec) || RnOppPickShortL3(sp, dec) || RnOppPickBatchC4(sp, dec)) {
        return true;
    }
    return RnOppPickC1Rows(sp, workerCap, dec) || RnOppPickLongC64(sp, workerCap, dec);
}

inline bool RnOppSelectRoute(const RnOppSpec& sp, RnOppDecision& dec)
{
    dec = {9u, 1u, 0ULL, 0ULL};
    if (sp.dimL == 1 && sp.elemTotal <= 8192 && sp.dimC <= 256) {
        dec.route = 1u;
        return true;
    }
    if (sp.epsVal > 0.0f && RnOppPickSpecialized(sp, dec)) {
        return true;
    }
    int64_t chunks = (sp.dimC + 63) >> 6;
    int64_t tasks = 0;
    if (__builtin_mul_overflow(sp.dimB, chunks, &tasks)) {
        return false;
    }
    int64_t limit = (sp.coreAvail > 20) ? 20 : sp.coreAvail;
    int64_t chosen = (tasks < limit) ? tasks : limit;
    dec.blocks = static_cast<uint32_t>((chosen > 0) ? chosen : 1);
    dec.loWord = static_cast<uint64_t>(static_cast<uint32_t>(sp.dimB))
        | ((static_cast<uint64_t>(static_cast<uint32_t>(sp.dimL)) & 0x7FFFFFFFULL) << 32)
        | (static_cast<uint64_t>(sp.affBit) << 63);
    dec.hiWord = static_cast<uint64_t>(static_cast<uint32_t>(sp.dimC))
        | (static_cast<uint64_t>(RnOppCastBits(sp.epsVal)) << 32);
    return true;
}

inline bool RnOppCheckDims(
    int64_t bDim, int64_t lDim, int64_t cDim,
    int64_t& totVal, int64_t& byteVal, int64_t& bcVal)
{
    int64_t u32Cap = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (bDim <= 0 || lDim <= 0 || cDim <= 0 || bDim > u32Cap) {
        return false;
    }
    if (lDim > u32Cap || cDim > u32Cap) {
        return false;
    }
    int64_t blVal = 0;
    if (__builtin_mul_overflow(bDim, lDim, &blVal) || __builtin_mul_overflow(blVal, cDim, &totVal)) {
        return false;
    }
    if (__builtin_mul_overflow(totVal, static_cast<int64_t>(4), &byteVal)) {
        return false;
    }
    return !__builtin_mul_overflow(bDim, cDim, &bcVal);
}

inline bool RnOppParseSpec(gert::TilingContext* context, RnOppSpec& sp)
{
    if (context == nullptr || context->GetInputTensor(0) == nullptr || context->GetAttrs() == nullptr) {
        return false;
    }
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    if (xStorage == nullptr || xStorage->GetOriginShape().GetDimNum() != 3) {
        return false;
    }
    const gert::Shape& sh = xStorage->GetOriginShape();
    int64_t totVal = 0;
    int64_t byteVal = 0;
    int64_t bcVal = 0;
    if (!RnOppCheckDims(sh.GetDim(0), sh.GetDim(1), sh.GetDim(2), totVal, byteVal, bcVal)) {
        return false;
    }
    const float* epsPtr = context->GetAttrs()->GetAttrPointer<float>(0);
    const bool* affPtr = context->GetAttrs()->GetAttrPointer<bool>(1);
    if (epsPtr == nullptr || affPtr == nullptr || !std::isfinite(*epsPtr) || *epsPtr < 0.0f) {
        return false;
    }
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = plat.GetCoreNumAiv();
    int64_t avail = (aivNum > 0u) ? static_cast<int64_t>(aivNum) : 1;
    int64_t dieCap = (avail >= 2) ? (((avail >> 1) > 20) ? 20 : (avail >> 1)) : 1;
    sp = {
        sh.GetDim(0), sh.GetDim(1), sh.GetDim(2), totVal, bcVal, byteVal,
        avail, dieCap, *epsPtr, *affPtr, (*affPtr ? 1u : 0u)
    };
    return true;
}

}

namespace ge {

static graphStatus RnInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* meanShape = context->GetOutputShape(1);
    gert::Shape* stdShape = context->GetOutputShape(2);
    if (xShape == nullptr || yShape == nullptr || meanShape == nullptr || stdShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    meanShape->SetDimNum(2);
    meanShape->SetDim(0, xShape->GetDim(0));
    meanShape->SetDim(1, xShape->GetDim(2));
    stdShape->SetDimNum(2);
    stdShape->SetDim(0, xShape->GetDim(0));
    stdShape->SetDim(1, xShape->GetDim(2));
    return GRAPH_SUCCESS;
}

static graphStatus RnInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    DataType dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    context->SetOutputDataType(1, dt);
    context->SetOutputDataType(2, dt);
    return GRAPH_SUCCESS;
}

}

namespace optiling {

static ge::graphStatus RnTilingFunc(gert::TilingContext* context)
{
    qiji_rn_opp::RnOppSpec sp{};
    if (!qiji_rn_opp::RnOppParseSpec(context, sp)) {
        return ge::GRAPH_FAILED;
    }
    qiji_rn_opp::RnOppDecision dec{};
    if (!qiji_rn_opp::RnOppSelectRoute(sp, dec)) {
        return ge::GRAPH_FAILED;
    }
    RevinNormTilingData tiling;
    tiling.set_routeId(dec.route);
    tiling.set_batchSize(static_cast<uint32_t>(sp.dimB));
    tiling.set_seqLen(static_cast<uint32_t>(sp.dimL));
    tiling.set_channels(static_cast<uint32_t>(sp.dimC));
    tiling.set_affineFlag(sp.affBit);
    tiling.set_eps(sp.epsVal);
    tiling.set_packLo(dec.loWord);
    tiling.set_packHi(dec.hiWord);
    context->SetBlockDim(dec.blocks);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}

#define QIJI_RN_OPP_MODE
#include "revin_norm_def.h"
