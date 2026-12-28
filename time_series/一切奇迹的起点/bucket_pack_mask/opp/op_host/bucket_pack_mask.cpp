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
#include "tiling/platform/platform_ascendc.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(BucketPackMaskTilingData)
    TILING_DATA_FIELD_DEF(int32_t, routeId);
    TILING_DATA_FIELD_DEF(int32_t, esz);
    TILING_DATA_FIELD_DEF(uint32_t, pad32);
    TILING_DATA_FIELD_DEF(uint32_t, lim);
    TILING_DATA_FIELD_DEF(int64_t, rows);
    TILING_DATA_FIELD_DEF(int64_t, cols);
    TILING_DATA_FIELD_DEF(int64_t, batch);
    TILING_DATA_FIELD_DEF(int64_t, ng);
    TILING_DATA_FIELD_DEF(int64_t, cap);
    TILING_DATA_FIELD_DEF(int64_t, workers);
    TILING_DATA_FIELD_DEF(uint64_t, sw);
    TILING_DATA_FIELD_DEF(uint64_t, lp);
    TILING_DATA_FIELD_DEF(uint64_t, gw);
    TILING_DATA_FIELD_DEF(uint64_t, ew);
    TILING_DATA_FIELD_DEF(int64_t, boundCount);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 64, bounds);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BucketPackMask, BucketPackMaskTilingData)

}

namespace qiji_bp_opp {

namespace {

static constexpr int64_t kOppMaxBuckets = 64;
static constexpr int64_t kOppStreamTile = 53248LL;

union OppPadCast {
    float fval;
    uint32_t uval;
};

struct OppBpPlan {
    int64_t boundCount;
    int64_t bounds[kOppMaxBuckets];
    uint64_t wordSw;
    uint64_t wordLp;
    uint64_t wordGw;
    uint64_t wordEw;
    int64_t dimRows;
    int64_t dimCols;
    int64_t dimBatch;
    int64_t dimNg;
    int64_t dimCap;
    int64_t numWorkers;
    uint32_t blockDim;
    uint32_t padWord;
    uint32_t dropLim;
    int32_t routeTag;
    int32_t elemBytes;
};

uint16_t OppCastF16(uint32_t bits)
{
    const uint32_t s = (bits >> 16) & 0x8000u;
    const int32_t xp = static_cast<int32_t>((bits >> 23) & 0xFFu);
    const uint32_t m = bits & 0x7FFFFFu;
    if (xp == 255) {
        return static_cast<uint16_t>(s | 0x7C00u | ((m != 0u) ? ((m >> 13) | 1u) : 0u));
    }
    const int32_t ue = xp - 112;
    if (ue >= 31) {
        return static_cast<uint16_t>(s | 0x7C00u);
    }
    if (ue <= 0) {
        if (ue < -10) {
            return static_cast<uint16_t>(s);
        }
        const uint32_t sh = (m | 0x800000u) >> (1 - ue);
        return static_cast<uint16_t>(s | ((sh + 0x1000u + ((sh >> 13) & 1u)) >> 13));
    }
    const uint32_t mant = (static_cast<uint32_t>(ue) << 10) | (m >> 13);
    const uint32_t tail = m & 0x1FFFu;
    const uint32_t inc = (tail > 0x1000u || (tail == 0x1000u && ((mant & 1u) != 0u))) ? 1u : 0u;
    return static_cast<uint16_t>(s | (mant + inc));
}

uint32_t OppEncodePad32(float padVal, bool halfType)
{
    OppPadCast c = {};
    c.fval = padVal;
    if (!halfType) {
        return c.uval;
    }
    const uint32_t h16 = static_cast<uint32_t>(OppCastF16(c.uval));
    return (h16 << 16) | h16;
}

uint16_t OppClampEdge(int64_t edgeVal, int64_t maxRows)
{
    if (edgeVal <= 0) {
        return 0u;
    }
    return static_cast<uint16_t>((edgeVal > maxRows) ? maxRows : edgeVal);
}

bool OppReadBounds(const gert::RuntimeAttrs* attrs, int64_t* outArr, int64_t& outLen)
{
    if (!attrs) {
        return false;
    }
    const auto* vec = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    if (!vec) {
        return false;
    }
    const int64_t sz = static_cast<int64_t>(vec->GetSize());
    if (sz <= 0 || sz > kOppMaxBuckets) {
        return false;
    }
    const auto* raw = reinterpret_cast<const int64_t*>(vec->GetData());
    if (!raw) {
        return false;
    }
    for (int64_t idx = 0; idx < sz; ++idx) {
        outArr[idx] = raw[idx];
    }
    outLen = sz;
    return true;
}

bool OppCheckSizes(int64_t rows, int64_t cols, int64_t ng, int64_t cap, int64_t esz, int64_t& pbytes)
{
    int64_t tmp0 = 0;
    int64_t tmp1 = 0;
    int64_t tmp2 = 0;
    int64_t tmp3 = 0;
    if (__builtin_mul_overflow(rows, cols, &tmp0) || __builtin_mul_overflow(tmp0, esz, &pbytes)) {
        return false;
    }
    if (__builtin_mul_overflow(ng, cap, &tmp1) || __builtin_mul_overflow(tmp1, cols, &tmp2)) {
        return false;
    }
    return !__builtin_mul_overflow(tmp2, esz, &tmp3);
}

bool OppTrySingleGroupRoute(OppBpPlan& plan, int64_t pbytes, int64_t singleDie)
{
    if (plan.dimNg != 1 || plan.dimCap != plan.dimRows || plan.dimRows <= 0) {
        return false;
    }
    if ((pbytes & 31) != 0) {
        return false;
    }
    if (pbytes <= 16384 && plan.dimBatch <= 63 && plan.dimRows <= 64) {
        const int64_t twoWk = (singleDie >= 2) ? 2 : 1;
        plan.routeTag = 3;
        plan.numWorkers = twoWk;
        plan.blockDim = static_cast<uint32_t>(twoWk);
        plan.wordSw = static_cast<uint64_t>(static_cast<uint32_t>(pbytes)) |
                      (static_cast<uint64_t>(static_cast<uint32_t>(plan.dimRows)) << 32) |
                      (static_cast<uint64_t>(1u) << 48) |
                      (static_cast<uint64_t>(static_cast<uint32_t>(plan.dimBatch)) << 56);
        return true;
    }
    const int64_t sdMix = (singleDie + 1) >> 1;
    const int64_t wk = ((sdMix > 0) ? sdMix : 1) * 2;
    int64_t minStream = 0;
    if (!__builtin_mul_overflow(wk, kOppStreamTile, &minStream) && pbytes >= minStream) {
        if (plan.dimBatch <= 4000 && plan.dimCap <= 0xFFFFFFLL) {
            plan.routeTag = 4;
            plan.numWorkers = wk;
            plan.blockDim = static_cast<uint32_t>(wk);
            plan.wordSw = static_cast<uint64_t>(plan.dimBatch) |
                          (static_cast<uint64_t>(plan.dimCap) << 16);
            plan.wordLp = static_cast<uint64_t>(pbytes);
            return true;
        }
    }
    return false;
}

void OppSelectRoute(OppBpPlan& plan, int64_t pbytes, int64_t singleDie)
{
    if (plan.dimNg == 0) {
        if (plan.dimBatch <= 64) {
            plan.routeTag = 1;
            plan.numWorkers = 1;
        } else {
            int64_t wk = (plan.dimBatch + 4095) / 4096;
            wk = (wk < 1) ? 1 : ((wk > singleDie) ? singleDie : wk);
            plan.routeTag = 2;
            plan.numWorkers = wk;
        }
        plan.blockDim = static_cast<uint32_t>(plan.numWorkers);
        return;
    }
    if (plan.dimCap == 0) {
        plan.routeTag = 0;
        plan.numWorkers = 1;
        plan.blockDim = 1;
        return;
    }
    if (OppTrySingleGroupRoute(plan, pbytes, singleDie)) {
        return;
    }
    plan.routeTag = 9;
    int64_t wk = 1;
    const int64_t gbytes = plan.dimCap * plan.dimCols * plan.elemBytes;
    if (plan.dimNg > 1 && ((plan.dimCap & 63) == 0) && ((gbytes & 63) == 0)) {
        wk = (plan.dimNg < singleDie) ? plan.dimNg : singleDie;
    }
    plan.numWorkers = wk;
    plan.blockDim = static_cast<uint32_t>(wk);
}

void OppStoreTiling(const OppBpPlan& plan, optiling::BucketPackMaskTilingData& out)
{
    out.set_routeId(plan.routeTag);
    out.set_esz(plan.elemBytes);
    out.set_pad32(plan.padWord);
    out.set_lim(plan.dropLim);
    out.set_rows(plan.dimRows);
    out.set_cols(plan.dimCols);
    out.set_batch(plan.dimBatch);
    out.set_ng(plan.dimNg);
    out.set_cap(plan.dimCap);
    out.set_workers(plan.numWorkers);
    out.set_sw(plan.wordSw);
    out.set_lp(plan.wordLp);
    out.set_gw(plan.wordGw);
    out.set_ew(plan.wordEw);
    out.set_boundCount(plan.boundCount);
    out.set_bounds(const_cast<int64_t*>(plan.bounds));
}

bool OppResolveGroupCap(
    const gert::InferShapeContext* context, const gert::Shape* outPacked,
    int64_t rows, int64_t cols, int64_t& ng, int64_t& cap)
{
    if (outPacked->GetDimNum() == 3 && outPacked->GetDim(2) == cols) {
        if (outPacked->GetDim(0) >= 0 && outPacked->GetDim(1) >= 0) {
            ng = outPacked->GetDim(0);
            cap = outPacked->GetDim(1);
            return true;
        }
    }
    int64_t tmpBounds[kOppMaxBuckets] = {};
    int64_t blen = 0;
    if (!OppReadBounds(context->GetAttrs(), tmpBounds, blen)) {
        return false;
    }
    ng = (rows > 0) ? blen : 0;
    cap = (ng > 0) ? rows : 0;
    return true;
}

bool OppValidatePlanDims(const OppBpPlan& plan)
{
    if (plan.dimRows < 0 || plan.dimCols <= 0 || plan.dimBatch <= 0) {
        return false;
    }
    return (plan.dimNg >= 0) && (plan.dimCap >= 0);
}

bool OppParseTilingInputs(gert::TilingContext* context, OppBpPlan& plan, int64_t& pbytes)
{
    const auto* seqsShape = context->GetInputShape(0);
    const auto* offShape = context->GetInputShape(1);
    const auto* packedShape = context->GetOutputShape(0);
    const auto* seqsDesc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    if (!seqsShape || !offShape || !packedShape || !seqsDesc || !attrs) {
        return false;
    }
    const auto& sOrigin = seqsShape->GetStorageShape();
    const auto& oOrigin = offShape->GetStorageShape();
    const auto& pOrigin = packedShape->GetStorageShape();
    if (sOrigin.GetDimNum() != 2 || oOrigin.GetDimNum() != 1 || pOrigin.GetDimNum() != 3) {
        return false;
    }
    plan.dimRows = sOrigin.GetDim(0);
    plan.dimCols = sOrigin.GetDim(1);
    plan.dimBatch = oOrigin.GetDim(0) - 1;
    plan.dimNg = pOrigin.GetDim(0);
    plan.dimCap = pOrigin.GetDim(1);
    if (!OppValidatePlanDims(plan) || !OppReadBounds(attrs, plan.bounds, plan.boundCount)) {
        return false;
    }
    const bool halfType = (seqsDesc->GetDataType() == ge::DT_FLOAT16);
    plan.elemBytes = halfType ? 2 : 4;
    const float* padPtr = attrs->GetAttrPointer<float>(1);
    plan.padWord = OppEncodePad32(padPtr ? *padPtr : 0.0f, halfType);
    plan.dropLim = OppClampEdge(plan.bounds[plan.boundCount - 1], plan.dimRows);
    return OppCheckSizes(
        plan.dimRows, plan.dimCols, plan.dimNg, plan.dimCap, plan.elemBytes, pbytes);
}

}

ge::graphStatus InferShapeBucketPackMask(gert::InferShapeContext* context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* seqsShape = context->GetInputShape(0);
    const gert::Shape* offShape = context->GetInputShape(1);
    gert::Shape* outPacked = context->GetOutputShape(0);
    gert::Shape* outMask = context->GetOutputShape(1);
    gert::Shape* outInv = context->GetOutputShape(2);
    gert::Shape* outCaps = context->GetOutputShape(3);
    if (!seqsShape || !offShape || !outPacked) {
        return ge::GRAPH_FAILED;
    }
    if (!outMask || !outInv || !outCaps) {
        return ge::GRAPH_FAILED;
    }
    if (seqsShape->GetDimNum() != 2 || offShape->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = seqsShape->GetDim(0);
    const int64_t cols = seqsShape->GetDim(1);
    const int64_t batch = offShape->GetDim(0) - 1;
    if (rows < 0 || cols <= 0 || batch <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t ng = 0;
    int64_t cap = 0;
    if (!OppResolveGroupCap(context, outPacked, rows, cols, ng, cap)) {
        return ge::GRAPH_FAILED;
    }
    outPacked->SetDimNum(3);
    outPacked->SetDim(0, ng);
    outPacked->SetDim(1, cap);
    outPacked->SetDim(2, cols);
    outMask->SetDimNum(2);
    outMask->SetDim(0, ng);
    outMask->SetDim(1, cap);
    outInv->SetDimNum(1);
    outInv->SetDim(0, batch);
    outCaps->SetDimNum(1);
    outCaps->SetDim(0, ng);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeBucketPackMask(gert::InferDataTypeContext* context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType seqDt = context->GetInputDataType(0);
    if (seqDt != ge::DT_FLOAT && seqDt != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, seqDt);
    context->SetOutputDataType(1, ge::DT_INT8);
    context->SetOutputDataType(2, ge::DT_INT32);
    context->SetOutputDataType(3, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingBucketPackMask(gert::TilingContext* context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    OppBpPlan plan = {};
    int64_t pbytes = 0;
    if (!OppParseTilingInputs(context, plan, pbytes)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    const int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    const int64_t singleDie = (aivNum >= 32) ? (aivNum >> 1) : ((aivNum > 0) ? aivNum : 1);
    OppSelectRoute(plan, pbytes, singleDie);

    optiling::BucketPackMaskTilingData tiling;
    OppStoreTiling(plan, tiling);
    context->SetBlockDim(plan.blockDim);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}

#define QIJI_BP_OPP_MODE
#include "bucket_pack_mask_def.h"
