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
#include <limits>

#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"
#include "sgemm_fp16_cube_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SgemmFp16CubeTilingData)
    TILING_DATA_FIELD_DEF(int32_t, batch);
    TILING_DATA_FIELD_DEF(int32_t, m);
    TILING_DATA_FIELD_DEF(int32_t, n);
    TILING_DATA_FIELD_DEF(int32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, route);
    TILING_DATA_FIELD_DEF(uint32_t, trFlags);
    TILING_DATA_FIELD_DEF(int32_t, param0);
    TILING_DATA_FIELD_DEF(int32_t, param1);
    TILING_DATA_FIELD_DEF(int32_t, kStep);
    TILING_DATA_FIELD_DEF(int32_t, splitPacked);
END_TILING_DATA_DEF;

namespace {

constexpr int64_t kMaxDim32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

struct ParsedGemmDesc {
    int32_t batch;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t sA;
    int32_t sB;
    bool tA;
    bool tB;
};

bool ValidDimI32(int64_t v)
{
    return v > 0 && v <= kMaxDim32;
}

bool ExtractAttrs(const gert::RuntimeAttrs* attrs, ParsedGemmDesc& out)
{
    if (attrs == nullptr) {
        return false;
    }
    const int64_t* pSA = attrs->GetInt(0);
    const int64_t* pSB = attrs->GetInt(1);
    const bool* pTA = attrs->GetBool(2);
    const bool* pTB = attrs->GetBool(3);
    if (pSA == nullptr || pSB == nullptr || pTA == nullptr || pTB == nullptr) {
        return false;
    }
    if (*pSA < -32 || *pSA > 32 || *pSB < -32 || *pSB > 32) {
        return false;
    }
    out.sA = static_cast<int32_t>(*pSA);
    out.sB = static_cast<int32_t>(*pSB);
    out.tA = *pTA;
    out.tB = *pTB;
    return true;
}

bool ExtractBatchProduct(const gert::Shape* sA, const gert::Shape* sB, size_t rank, int64_t& batchOut)
{
    int64_t prod = 1;
    for (size_t d = 0U; d + 2U < rank; ++d) {
        const int64_t dimA = sA->GetDim(d);
        if (dimA <= 0 || dimA != sB->GetDim(d)) {
            return false;
        }
        if (__builtin_mul_overflow(prod, dimA, &prod)) {
            return false;
        }
    }
    batchOut = prod;
    return ValidDimI32(prod);
}

bool ExtractGemmDims(const gert::Shape* sA, const gert::Shape* sB, ParsedGemmDesc& out)
{
    if (sA == nullptr || sB == nullptr) {
        return false;
    }
    const size_t rank = sA->GetDimNum();
    if (rank < 2U || sB->GetDimNum() != rank) {
        return false;
    }
    int64_t batchProd = 1;
    if (!ExtractBatchProduct(sA, sB, rank, batchProd)) {
        return false;
    }
    const int64_t mDim = out.tA ? sA->GetDim(rank - 1U) : sA->GetDim(rank - 2U);
    const int64_t kA = out.tA ? sA->GetDim(rank - 2U) : sA->GetDim(rank - 1U);
    const int64_t kB = out.tB ? sB->GetDim(rank - 1U) : sB->GetDim(rank - 2U);
    const int64_t nDim = out.tB ? sB->GetDim(rank - 2U) : sB->GetDim(rank - 1U);
    if (kA != kB || !ValidDimI32(mDim) || !ValidDimI32(nDim) || !ValidDimI32(kA)) {
        return false;
    }
    out.batch = static_cast<int32_t>(batchProd);
    out.m = static_cast<int32_t>(mDim);
    out.n = static_cast<int32_t>(nDim);
    out.k = static_cast<int32_t>(kA);
    return true;
}

bool WriteOutShape(gert::InferShapeContext* ctx, const gert::Shape* sA, const ParsedGemmDesc& desc)
{
    gert::Shape* outShape = ctx->GetOutputShape(0);
    if (outShape == nullptr) {
        return false;
    }
    const size_t rank = sA->GetDimNum();
    outShape->SetDimNum(rank);
    for (size_t d = 0U; d + 2U < rank; ++d) {
        outShape->SetDim(d, sA->GetDim(d));
    }
    outShape->SetDim(rank - 2U, desc.m);
    outShape->SetDim(rank - 1U, desc.n);
    return true;
}

bool VerifyOutShape(gert::TilingContext* ctx, const gert::Shape* sA, const ParsedGemmDesc& desc)
{
    const gert::StorageShape* outStorage = ctx->GetOutputShape(0);
    if (outStorage == nullptr) {
        return false;
    }
    const gert::Shape& outShape = outStorage->GetStorageShape();
    const size_t rank = sA->GetDimNum();
    if (outShape.GetDimNum() != rank) {
        return false;
    }
    for (size_t d = 0U; d + 2U < rank; ++d) {
        if (outShape.GetDim(d) != sA->GetDim(d)) {
            return false;
        }
    }
    return (outShape.GetDim(rank - 2U) == desc.m) && (outShape.GetDim(rank - 1U) == desc.n);
}

ge::graphStatus InferSgemmShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ParsedGemmDesc desc{};
    const gert::Shape* sA = ctx->GetInputShape(0);
    const gert::Shape* sB = ctx->GetInputShape(1);
    if (!ExtractAttrs(ctx->GetAttrs(), desc) || !ExtractGemmDims(sA, sB, desc)) {
        return ge::GRAPH_FAILED;
    }
    return WriteOutShape(ctx, sA, desc) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus InferSgemmDtype(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileSgemmFp16Cube(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ParsedGemmDesc desc{};
    const gert::Shape* sA = &ctx->GetInputShape(0)->GetStorageShape();
    const gert::Shape* sB = &ctx->GetInputShape(1)->GetStorageShape();
    if (!ExtractAttrs(ctx->GetAttrs(), desc) || !ExtractGemmDims(sA, sB, desc) || !VerifyOutShape(ctx, sA, desc)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t aicNum = platform.GetCoreNumAic();
    const uint32_t sysWs = platform.GetLibApiWorkSpaceSize();
    SgemmFp16CubeTiling plan{};
    sg_tiling::BuildSgemmTilingPlan(
        desc.batch, desc.m, desc.n, desc.k, desc.sA, desc.sB,
        desc.tA, desc.tB, static_cast<int32_t>(aicNum), plan);

    SgemmFp16CubeTilingData data;
    data.set_batch(plan.batch);
    data.set_m(plan.m);
    data.set_n(plan.n);
    data.set_k(plan.k);
    data.set_route(plan.route);
    data.set_trFlags(plan.trFlags);
    data.set_param0(plan.param0);
    data.set_param1(plan.param1);
    data.set_kStep(plan.kStep);
    data.set_splitPacked(plan.splitPacked);

    auto* raw = ctx->GetRawTilingData();
    size_t* ws = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = static_cast<size_t>(plan.workspaceBytes) + static_cast<size_t>(sysWs);
    ctx->SetBlockDim(plan.blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}

REGISTER_TILING_DATA_CLASS(SgemmFp16Cube, SgemmFp16CubeTilingData)

}

#define SGEMM_FP16_CUBE_OPP
#include "sgemm_fp16_cube_def.h"
