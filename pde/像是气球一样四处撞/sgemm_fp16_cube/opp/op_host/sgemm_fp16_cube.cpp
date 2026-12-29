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

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "sgemm_fp16_cube_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(SgemmFp16CubeTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, sA);
TILING_DATA_FIELD_DEF(uint32_t, sB);
TILING_DATA_FIELD_DEF(uint32_t, transA);
TILING_DATA_FIELD_DEF(uint32_t, transB);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SgemmFp16Cube, SgemmFp16CubeTilingData)

namespace
{

bool ReadSgemmAttrs(const gert::RuntimeAttrs* attrs, int64_t* sA, int64_t* sB, bool* transA, bool* transB)
{
    if (attrs == nullptr || sA == nullptr || sB == nullptr || transA == nullptr || transB == nullptr)
    {
        return false;
    }
    const int64_t* saPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* sbPtr = attrs->GetAttrPointer<int64_t>(1);
    const bool* taPtr = attrs->GetAttrPointer<bool>(2);
    const bool* tbPtr = attrs->GetAttrPointer<bool>(3);
    *sA = (saPtr != nullptr) ? *saPtr : 11;
    *sB = (sbPtr != nullptr) ? *sbPtr : 11;
    *transA = (taPtr != nullptr) ? *taPtr : false;
    *transB = (tbPtr != nullptr) ? *tbPtr : false;
    return true;
}

bool ExtractLogicalDims(const gert::Shape* sa, const gert::Shape* sb, bool transA, bool transB, int64_t* b, int64_t* m,
                        int64_t* n, int64_t* k)
{
    if (sa == nullptr || sb == nullptr || sa->GetDimNum() != 3U || sb->GetDimNum() != 3U)
    {
        return false;
    }
    if (sa->GetDim(0) != sb->GetDim(0))
    {
        return false;
    }
    *b = sa->GetDim(0);
    *m = transA ? sa->GetDim(2) : sa->GetDim(1);
    const int64_t kA = transA ? sa->GetDim(1) : sa->GetDim(2);
    const int64_t kB = transB ? sb->GetDim(2) : sb->GetDim(1);
    *n = transB ? sb->GetDim(1) : sb->GetDim(2);
    if (kA != kB)
    {
        return false;
    }
    *k = kA;
    return true;
}

struct LogicalProblem
{
    int64_t b, m, n, k, sA, sB;
    bool transA, transB;
};

bool ParseLogicalProblem(const gert::Shape* sa, const gert::Shape* sb, const gert::RuntimeAttrs* attrs,
                         LogicalProblem* out)
{
    if (out == nullptr || !ReadSgemmAttrs(attrs, &out->sA, &out->sB, &out->transA, &out->transB))
    {
        return false;
    }
    return ExtractLogicalDims(sa, sb, out->transA, out->transB, &out->b, &out->m, &out->n, &out->k);
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr || ctx->GetOutputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    LogicalProblem p{};
    if (!ParseLogicalProblem(ctx->GetInputShape(0), ctx->GetInputShape(1), ctx->GetAttrs(), &p))
    {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outC = ctx->GetOutputShape(0);
    outC->SetDimNum(3);
    outC->SetDim(0, p.b);
    outC->SetDim(1, p.m);
    outC->SetDim(2, p.n);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_FLOAT || ctx->GetInputDataType(1) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WriteTiling(gert::TilingContext* ctx, const sgemm_fp16_cube::SgemmFp16CubeTilingPlan& plan,
                            uint64_t userWsBytes)
{
    SgemmFp16CubeTilingData data;
    data.set_batch(plan.batch);
    data.set_m(plan.m);
    data.set_n(plan.n);
    data.set_k(plan.k);
    data.set_sA(plan.sA);
    data.set_sB(plan.sB);
    data.set_transA(plan.transA);
    data.set_transB(plan.transB);
    data.set_blockDim(plan.blockDim);
    data.set_reserved(plan.reserved);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    size_t* wsSizes = ctx->GetWorkspaceSizes(1);
    if (wsSizes == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysBytes = 0U;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
        sysBytes = plat.GetLibApiWorkSpaceSize();
    }
    wsSizes[0] = sysBytes + static_cast<size_t>(userWsBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    LogicalProblem p{};
    sgemm_fp16_cube::SgemmFp16CubeTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!ParseLogicalProblem(&ctx->GetInputShape(0)->GetStorageShape(), &ctx->GetInputShape(1)->GetStorageShape(),
                             ctx->GetAttrs(), &p) ||
        !sgemm_fp16_cube::PlanSgemmFp16Cube(p.b, p.m, p.n, p.k, p.sA, p.sB, p.transA, p.transB, &plan, &userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTiling(ctx, plan, userWs);
}

}  // namespace
}  // namespace optiling

#define SGEMM_FP16_CUBE_OPP
#include "sgemm_fp16_cube_def.h"
