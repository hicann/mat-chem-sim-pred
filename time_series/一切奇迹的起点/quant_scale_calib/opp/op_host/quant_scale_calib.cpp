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
#include "tiling/platform/platform_ascendc.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(QuantScaleCalibTilingData)
TILING_DATA_FIELD_DEF(int64_t, M);
TILING_DATA_FIELD_DEF(int64_t, C);
TILING_DATA_FIELD_DEF(uint64_t, p0);
TILING_DATA_FIELD_DEF(uint64_t, p1);
TILING_DATA_FIELD_DEF(uint64_t, p2);
TILING_DATA_FIELD_DEF(uint64_t, p3);
TILING_DATA_FIELD_DEF(int32_t, routeId);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuantScaleCalib, QuantScaleCalibTilingData)

}

namespace qiji_qs_opp {

namespace {

union QsOppFloatBits {
    float f;
    uint32_t u;
};

struct QsOppRoutePlan {
    int32_t routeId;
    uint32_t blockDim;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
};

struct QsOppPctPacked {
    int32_t lo0;
    int32_t lo1;
    int32_t hi0;
    int32_t hi1;
    uint32_t fLoBits;
    uint32_t fHiBits;
};

struct QsOppInputSpec {
    int64_t rows;
    int64_t cols;
    int64_t elems;
    int32_t mode;
    int64_t qmin;
    int64_t qmax;
    float pct;
};

uint32_t QsOppPackF32(float val)
{
    QsOppFloatBits u;
    u.f = val;
    return u.u;
}

bool QsOppIsPow2(int64_t v)
{
    return (v > 0) && ((v & (v - 1)) == 0);
}

bool QsOppIsSymSmallCol(int64_t cols)
{
    return (cols == 2) || (cols == 4) || (cols == 8) || (cols == 16);
}

QsOppPctPacked QsOppCalcPct(int64_t rows, float pct)
{
    double pd = static_cast<double>(pct);
    int64_t scaled = static_cast<int64_t>(pd * 100.0 + ((pd >= 0.0) ? 0.5 : -0.5));
    double nm1 = static_cast<double>(rows - 1);
    double pHi = nm1 * (pd / 100.0);
    double pLo = nm1 * ((100.0 - pd) / 100.0);
    if (std::fabs(static_cast<double>(scaled) - pd * 100.0) < 1e-2) {
        int64_t p1e6 = scaled * 100LL;
        pHi = static_cast<double>((rows - 1) * p1e6) / 1000000.0;
        pLo = static_cast<double>((rows - 1) * (1000000LL - p1e6)) / 1000000.0;
    } else if (pd > 99.0 && pd < 100.0) {
        double rem = 100.0 - pd;
        int64_t r1e4 = static_cast<int64_t>(rem * 10000.0 + 0.5);
        if (r1e4 >= 1 && std::fabs(static_cast<double>(r1e4) - rem * 10000.0) < 0.05) {
            int64_t p1e6 = 1000000LL - r1e4;
            pHi = static_cast<double>((rows - 1) * p1e6) / 1000000.0;
            pLo = static_cast<double>((rows - 1) * (1000000LL - p1e6)) / 1000000.0;
        }
    }
    int32_t maxIdx = static_cast<int32_t>(rows - 1);
    int32_t h0 = static_cast<int32_t>(pHi);
    int32_t l0 = static_cast<int32_t>(pLo);
    h0 = (h0 < 0) ? 0 : ((h0 > maxIdx) ? maxIdx : h0);
    l0 = (l0 < 0) ? 0 : ((l0 > maxIdx) ? maxIdx : l0);
    QsOppPctPacked res;
    res.hi0 = h0;
    res.hi1 = (h0 + 1 < rows) ? (h0 + 1) : maxIdx;
    res.lo0 = l0;
    res.lo1 = (l0 + 1 < rows) ? (l0 + 1) : maxIdx;
    res.fHiBits = QsOppPackF32(static_cast<float>(pHi - static_cast<double>(h0)));
    res.fLoBits = QsOppPackF32(static_cast<float>(pLo - static_cast<double>(l0)));
    return res;
}

bool QsOppMatchFastRoutes(const QsOppInputSpec& s, uint64_t qr16, QsOppRoutePlan& plan)
{
    if (s.mode == 0 && s.cols == 1 && s.elems <= 32) {
        plan.routeId = 0;
        plan.blockDim = 1u;
        plan.p0 = (static_cast<uint64_t>(static_cast<uint32_t>(s.elems)) << 32) | qr16;
        return true;
    }
    bool alignedTiny = (s.mode != 2) && (s.elems >= 64) && (s.elems <= 8192) && ((s.elems & 63) == 0);
    if (!alignedTiny || !QsOppIsPow2(s.elems >> 6)) {
        return false;
    }
    uint64_t cfg = (static_cast<uint64_t>(static_cast<uint16_t>(s.elems)) << 48) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.cols)) << 40) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.mode)) << 32) | qr16;
    if ((s.mode == 0 || s.mode == 3) && s.qmin <= -s.qmax && QsOppIsSymSmallCol(s.cols)) {
        plan.routeId = 1;
        plan.blockDim = 1u;
        plan.p0 = cfg;
        return true;
    }
    if (s.mode == 1 && (s.cols == 4 || s.cols == 8)) {
        plan.routeId = 2;
        plan.blockDim = 1u;
        plan.p0 = cfg;
        return true;
    }
    return false;
}

bool QsOppCheckPctMode(const QsOppInputSpec& s, int64_t aivNum, bool& top2, bool& topk)
{
    bool shapeOk = (s.mode == 2) && (s.elems <= 8192) && (s.rows >= 4) && (s.rows <= 4096);
    if (!shapeOk || (s.elems & 63) != 0) {
        return false;
    }
    float tail = (100.0f - s.pct) * static_cast<float>(s.rows - 1);
    top2 = (s.cols == 8) && ((s.elems >> 6) >= 2) && QsOppIsPow2(s.elems >> 6) && (tail <= 105.0f);
    topk = (s.cols == 4) && (s.rows >= 512) && ((s.rows & 63) == 0) && QsOppIsPow2(s.rows / 64);
    topk = topk && (tail <= 2305.0f) && (aivNum >= 2);
    return top2 || topk;
}

bool QsOppMatchPctRoutes(const QsOppInputSpec& s, uint64_t qr16, int64_t aivNum, QsOppRoutePlan& plan)
{
    bool top2 = false;
    bool topk = false;
    if (!QsOppCheckPctMode(s, aivNum, top2, topk)) {
        return false;
    }
    QsOppPctPacked pk = QsOppCalcPct(s.rows, s.pct);
    plan.p0 = (static_cast<uint64_t>(static_cast<uint16_t>(s.rows)) << 48) |
        (static_cast<uint64_t>(static_cast<uint16_t>(s.cols)) << 32) | qr16;
    plan.p1 = (static_cast<uint64_t>(static_cast<uint16_t>(pk.hi1)) << 48) |
        (static_cast<uint64_t>(static_cast<uint16_t>(pk.hi0)) << 32) |
        (static_cast<uint64_t>(static_cast<uint16_t>(pk.lo1)) << 16) |
        static_cast<uint64_t>(static_cast<uint16_t>(pk.lo0));
    plan.p2 = (static_cast<uint64_t>(pk.fHiBits) << 32) | static_cast<uint64_t>(pk.fLoBits);
    plan.p3 = static_cast<uint64_t>(QsOppPackF32(s.pct));
    if (top2 && (s.rows - pk.hi0) <= 2 && (pk.lo1 + 1) <= 2) {
        plan.routeId = 3;
        plan.blockDim = 1u;
        return true;
    }
    if (topk) {
        plan.routeId = 4;
        plan.blockDim = 2u;
        return true;
    }
    return false;
}

bool QsOppMatchWide128(const QsOppInputSpec& s, uint64_t modeQR, int64_t aivNum, QsOppRoutePlan& plan)
{
    bool wideRows = (s.elems > 8192) && (s.rows >= 2) && (s.rows <= 64) && ((s.rows & 1) == 0);
    bool wideCols = (s.cols >= 128) && ((s.cols & 127) == 0) && (s.cols * 4 <= 65535LL * 32LL);
    if (!wideRows || !wideCols) {
        return false;
    }
    int64_t blk = ((s.cols >> 7) < aivNum) ? (s.cols >> 7) : aivNum;
    plan.routeId = 5;
    plan.blockDim = static_cast<uint32_t>((blk < 1) ? 1 : blk);
    plan.p0 = modeQR;
    return true;
}

bool QsOppMatchLargeRoutes(const QsOppInputSpec& s, uint64_t qr16, int64_t aivNum, QsOppRoutePlan& plan)
{
    if (s.mode != 0 && s.mode != 3) {
        return false;
    }
    uint64_t modeQR = (static_cast<uint64_t>(static_cast<uint32_t>(s.mode)) << 32) | qr16;
    if (QsOppMatchWide128(s, modeQR, aivNum, plan)) {
        return true;
    }
    bool splitCore = (s.cols == 2048) && (aivNum >= 16) && (aivNum <= 64);
    if (splitCore && s.rows >= 4 * aivNum + 8 && s.rows <= 128 * aivNum) {
        plan.routeId = 6;
        plan.blockDim = static_cast<uint32_t>(aivNum);
        plan.p0 = modeQR;
        return true;
    }
    return false;
}

uint32_t QsOppFallbackBlk(const QsOppInputSpec& s, int64_t aivNum)
{
    bool small = (s.mode != 2 && s.elems <= 8192) || (s.mode == 2 && s.elems <= 8192 && s.rows <= 4096);
    if (aivNum <= 1 || s.cols < 64 || small) {
        return 1u;
    }
    int64_t chunks = s.cols / 64;
    int64_t blk = (aivNum < chunks) ? aivNum : chunks;
    return static_cast<uint32_t>((blk < 1) ? 1 : blk);
}

QsOppRoutePlan QsOppPlanRoutes(const QsOppInputSpec& s, int64_t aivNum)
{
    QsOppRoutePlan plan = {7, 1u, 0u, 0u, 0u, 0u};
    bool i16Ok = (s.qmin >= -32768) && (s.qmin <= 32767) && (s.qmax >= -32768) && (s.qmax <= 32767);
    uint64_t qr16 = (static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(s.qmax))) << 16) |
        static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(s.qmin)));
    if (i16Ok && QsOppMatchFastRoutes(s, qr16, plan)) {
        return plan;
    }
    if (i16Ok && QsOppMatchPctRoutes(s, qr16, aivNum, plan)) {
        return plan;
    }
    if (i16Ok && QsOppMatchLargeRoutes(s, qr16, aivNum, plan)) {
        return plan;
    }
    plan.routeId = 7;
    plan.blockDim = QsOppFallbackBlk(s, aivNum);
    plan.p0 = (static_cast<uint64_t>(static_cast<uint32_t>(s.mode)) << 32) | static_cast<uint64_t>(QsOppPackF32(s.pct));
    plan.p1 = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(s.qmax))) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(s.qmin)));
    return plan;
}

bool QsOppParseSpec(gert::TilingContext* context, QsOppInputSpec& spec)
{
    const gert::StorageShape* xDesc = context->GetInputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (xDesc == nullptr || attrs == nullptr) {
        return false;
    }
    const int64_t* modePtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* qminPtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* qmaxPtr = attrs->GetAttrPointer<int64_t>(2);
    const float* pctPtr = attrs->GetAttrPointer<float>(3);
    if (modePtr == nullptr || qminPtr == nullptr || qmaxPtr == nullptr || pctPtr == nullptr) {
        return false;
    }
    const gert::Shape& shp = xDesc->GetStorageShape();
    size_t rank = shp.GetDimNum();
    if (rank < 1) {
        return false;
    }
    int64_t elems = 1;
    for (size_t d = 0; d < rank; ++d) {
        int64_t dim = shp.GetDim(d);
        int64_t nextVal = 0;
        if (dim <= 0 || __builtin_mul_overflow(elems, dim, &nextVal)) {
            return false;
        }
        elems = nextVal;
    }
    int64_t cols = shp.GetDim(rank - 1);
    if (cols == 0 || cols < 0) {
        return false;
    }
    spec.rows = (cols == 0) ? 0 : (elems / cols);
    spec.cols = cols;
    spec.elems = elems;
    spec.mode = static_cast<int32_t>(*modePtr);
    spec.qmin = *qminPtr;
    spec.qmax = *qmaxPtr;
    spec.pct = *pctPtr;
    return true;
}

bool QsOppAttrsValid(const QsOppInputSpec& spec)
{
    if (spec.mode < 0 || spec.mode > 3 || spec.qmin >= spec.qmax) {
        return false;
    }
    if (spec.mode != 1 && spec.qmax <= 0) {
        return false;
    }
    if (!std::isfinite(spec.pct) || spec.pct <= 0.0f || spec.pct > 100.0f) {
        return false;
    }
    return spec.rows > 0;
}

}

static ge::graphStatus InferShapeQuantScaleCalib(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* sShape = context->GetOutputShape(0);
    gert::Shape* zShape = context->GetOutputShape(1);
    gert::Shape* qShape = context->GetOutputShape(2);
    if (xShape == nullptr || sShape == nullptr || zShape == nullptr || qShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    size_t rank = xShape->GetDimNum();
    if (rank < 1) {
        return ge::GRAPH_FAILED;
    }
    int64_t cDim = xShape->GetDim(rank - 1);
    sShape->SetDimNum(1);
    sShape->SetDim(0, cDim);
    zShape->SetDimNum(1);
    zShape->SetDim(0, cDim);
    *qShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeQuantScaleCalib(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingQuantScaleCalib(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    QsOppInputSpec spec = {};
    if (!QsOppParseSpec(context, spec) || !QsOppAttrsValid(spec)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    int64_t aivNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    if (aivNum < 1) {
        aivNum = 1;
    }
    QsOppRoutePlan plan = QsOppPlanRoutes(spec, aivNum);
    optiling::QuantScaleCalibTilingData tiling;
    tiling.set_M(spec.rows);
    tiling.set_C(spec.cols);
    tiling.set_p0(plan.p0);
    tiling.set_p1(plan.p1);
    tiling.set_p2(plan.p2);
    tiling.set_p3(plan.p3);
    tiling.set_routeId(plan.routeId);
    context->SetBlockDim(plan.blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}

#define QIJI_QS_OPP_MODE
#include "quant_scale_calib_def.h"
