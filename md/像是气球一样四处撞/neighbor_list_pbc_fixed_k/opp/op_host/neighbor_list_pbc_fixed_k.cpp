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

#include "neighbor_list_pbc_fixed_k_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(NeighborListPbcFixedKTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, atoms);
TILING_DATA_FIELD_DEF(uint32_t, kCap);
TILING_DATA_FIELD_DEF(uint32_t, rcutBits);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, wsPerCoreBytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NeighborListPbcFixedK, NeighborListPbcFixedKTilingData)

namespace
{

bool ReadNlAttrs(const gert::RuntimeAttrs* attrs, float* rCut, int64_t* kCap)
{
    if (attrs == nullptr || rCut == nullptr || kCap == nullptr)
    {
        return false;
    }
    const float* rP = attrs->GetAttrPointer<float>(0);
    const int64_t* kP = attrs->GetAttrPointer<int64_t>(1);
    *rCut = (rP != nullptr) ? *rP : 5.0F;
    *kCap = (kP != nullptr) ? *kP : 64;
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = neighbor_list_pbc_fixed_k::kDefaultMaxCores;
    if (ctx != nullptr && ctx->GetPlatformInfo() != nullptr)
    {
        auto plat = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
        const uint32_t aiv = plat.GetCoreNumAiv();
        if (aiv > 0U)
        {
            avail = aiv;
        }
    }
    return avail;
}

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx,
                                  const neighbor_list_pbc_fixed_k::NeighborListTilingPlan& plan, uint64_t wsBytes)
{
    NeighborListPbcFixedKTilingData data;
    data.set_batch(plan.batch);
    data.set_atoms(plan.atoms);
    data.set_kCap(plan.kCap);
    data.set_rcutBits(plan.rcutBits);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.set_wsPerCoreBytes(plan.wsPerCoreBytes);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    size_t* ws = ctx->GetWorkspaceSizes(1);
    if (ws == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysBytes = 0U;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
        sysBytes = plat.GetLibApiWorkSpaceSize();
    }
    ws[0] = sysBytes + static_cast<size_t>(wsBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* posS = ctx->GetInputShape(0);
    gert::Shape* idxS = ctx->GetOutputShape(0);
    gert::Shape* distS = ctx->GetOutputShape(1);
    gert::Shape* numS = ctx->GetOutputShape(2);
    float rCut = 5.0F;
    int64_t kCap = 64;
    if (posS == nullptr || idxS == nullptr || distS == nullptr || numS == nullptr || posS->GetDimNum() != 3U ||
        posS->GetDim(2) != 3 || !ReadNlAttrs(ctx->GetAttrs(), &rCut, &kCap) || kCap < 1 ||
        kCap > neighbor_list_pbc_fixed_k::kMaxK)
    {
        return ge::GRAPH_FAILED;
    }
    idxS->SetDimNum(3);
    idxS->SetDim(0, posS->GetDim(0));
    idxS->SetDim(1, posS->GetDim(1));
    idxS->SetDim(2, kCap);
    *distS = *idxS;
    numS->SetDimNum(2);
    numS->SetDim(0, posS->GetDim(0));
    numS->SetDim(1, posS->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT || ctx->GetInputDataType(1) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_INT32);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    ctx->SetOutputDataType(2, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& posS = ctx->GetInputShape(0)->GetStorageShape();
    const gert::Shape& boxS = ctx->GetInputShape(1)->GetStorageShape();
    float rCut = 5.0F;
    int64_t kCap = 64;
    if (posS.GetDimNum() != 3U || boxS.GetDimNum() != 3U || posS.GetDim(2) != 3 || boxS.GetDim(0) != posS.GetDim(0) ||
        boxS.GetDim(1) != 3 || boxS.GetDim(2) != 3 || !ReadNlAttrs(ctx->GetAttrs(), &rCut, &kCap))
    {
        return ge::GRAPH_FAILED;
    }
    neighbor_list_pbc_fixed_k::NeighborListTilingPlan plan{};
    uint64_t wsBytes = 0ULL;
    if (!neighbor_list_pbc_fixed_k::PlanNeighborListPbcFixedK(posS.GetDim(0), posS.GetDim(1), kCap, rCut,
                                                              ResolveCoreNum(ctx), &plan, &wsBytes))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan, wsBytes);
}

}  // namespace
}  // namespace optiling

#define NEIGHBOR_LIST_PBC_FIXED_K_OPP
#include "neighbor_list_pbc_fixed_k_def.h"
