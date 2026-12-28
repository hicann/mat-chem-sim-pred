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
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SphericalHarmonicsYlmTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalPoints);
TILING_DATA_FIELD_DEF(int64_t, chunkPoints);
TILING_DATA_FIELD_DEF(int32_t, lmax);
TILING_DATA_FIELD_DEF(int32_t, pathKind);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SphericalHarmonicsYlm, SphericalHarmonicsYlmTilingData)

}

namespace qiji_sh_opp {

struct OppDispatchPlan {
    int64_t totalPts;
    int64_t chunkPts;
    uint32_t gridDim;
    int32_t degree;
    int32_t modeId;
};

static int64_t ComputeAlignedChunk(int64_t numPts, int64_t numBlks) {
    if (numBlks == 0 || numBlks <= 1) {
        return numPts;
    }
    int64_t ceilPerBlk = (numBlks == 0) ? numPts : ((numPts + numBlks - 1) / numBlks);
    return (ceilPerBlk + 7) & ~7LL;
}

static int64_t ClampGridDim(int64_t rawBlks, int64_t cap) {
    if (rawBlks < 1) {
        return 1;
    }
    return (rawBlks > cap) ? cap : rawBlks;
}

static int64_t FitVg64Blocks(int64_t numPts, int64_t initBlks, int64_t cap) {
    int64_t blks = ClampGridDim(initBlks, cap);
    while (blks < cap && ComputeAlignedChunk(numPts, blks) > 64) {
        ++blks;
    }
    return blks;
}

static void PlanDegree01(int64_t numPts, int32_t deg, int64_t cap, OppDispatchPlan& plan) {
    if (deg == 0) {
        if (numPts == 1) {
            plan = {numPts, 1, 1U, deg, 0};
            return;
        }
        int64_t blks = ClampGridDim((numPts + 255) / 256, cap);
        plan = {numPts, ComputeAlignedChunk(numPts, blks), static_cast<uint32_t>(blks), deg, 1};
        return;
    }
    if (numPts == 1) {
        plan = {numPts, 1, 1U, deg, 2};
        return;
    }
    if (numPts <= 21) {
        plan = {numPts, numPts, 1U, deg, 3};
        return;
    }
    if (numPts <= 512 && numPts <= cap * 64) {
        int64_t blks = FitVg64Blocks(numPts, (numPts + 63) / 64, cap);
        int64_t chk = ComputeAlignedChunk(numPts, blks);
        plan = {numPts, chk, static_cast<uint32_t>(blks), deg, (chk <= 64) ? 4 : 5};
        return;
    }
    int64_t blks = ClampGridDim((numPts + 63) / 64, cap);
    plan = {numPts, ComputeAlignedChunk(numPts, blks), static_cast<uint32_t>(blks), deg, 5};
}

static void PlanDegree2(int64_t numPts, int64_t cap, OppDispatchPlan& plan) {
    if (numPts <= 2) {
        plan = {numPts, numPts, 1U, 2, 6};
    } else if (numPts <= 21) {
        plan = {numPts, numPts, 1U, 2, 7};
    } else {
        int64_t blks = ClampGridDim((numPts + 63) / 64, cap);
        plan = {numPts, ComputeAlignedChunk(numPts, blks), static_cast<uint32_t>(blks), 2, 8};
    }
}

static void PlanDegreeLow(int64_t numPts, int32_t deg, int64_t cap, OppDispatchPlan& plan) {
    if (deg <= 1) {
        PlanDegree01(numPts, deg, cap, plan);
    } else {
        PlanDegree2(numPts, cap, plan);
    }
}

static void PlanDegreeHigh(int64_t numPts, int32_t deg, int64_t cap, OppDispatchPlan& plan) {
    if (deg == 3) {
        if (numPts <= 4) {
            plan = {numPts, numPts, 1U, deg, 9};
            return;
        }
        if (numPts <= 21) {
            plan = {numPts, numPts, 1U, deg, 10};
            return;
        }
        if (numPts <= 512 && numPts <= cap * 64) {
            int64_t blks = FitVg64Blocks(numPts, (numPts + 55) / 56, cap);
            int64_t chk = ComputeAlignedChunk(numPts, blks);
            plan = {numPts, chk, static_cast<uint32_t>(blks), deg, (chk <= 64) ? 11 : 12};
            return;
        }
        int64_t blks = (numPts + 127) / 128;
        blks = (blks > cap) ? cap : ((blks < 1) ? 1 : blks);
        plan = {numPts, ComputeAlignedChunk(numPts, blks), static_cast<uint32_t>(blks), deg, 12};
        return;
    }
    if (numPts <= 8) {
        plan = {numPts, numPts, 1U, deg, 13};
        return;
    }
    if (numPts <= 64) {
        plan = {numPts, numPts, 1U, deg, 14};
        return;
    }
    if (numPts <= 128 && numPts <= cap * 64) {
        int64_t blks = FitVg64Blocks(numPts, (numPts + 63) / 64, cap);
        int64_t chk = ComputeAlignedChunk(numPts, blks);
        plan = {numPts, chk, static_cast<uint32_t>(blks), deg, (chk <= 64) ? 14 : 15};
        return;
    }
    int64_t blks = (numPts + 511) / 512;
    blks = (blks > cap) ? cap : ((blks < 1) ? 1 : blks);
    plan = {numPts, ComputeAlignedChunk(numPts, blks), static_cast<uint32_t>(blks), deg, 15};
}

static bool ExtractTotalAndDegree(
    const gert::Shape& dirShape, const gert::RuntimeAttrs* attrs,
    int64_t& totalOut, int32_t& degOut) {
    if (attrs == nullptr || dirShape.GetDimNum() != 4 || dirShape.GetDim(3) != 3) {
        return false;
    }
    const int64_t* lmaxAttr = attrs->GetInt(0);
    if (lmaxAttr == nullptr || *lmaxAttr < 0 || *lmaxAttr > 4) {
        return false;
    }
    int64_t d0 = dirShape.GetDim(0);
    int64_t d1 = dirShape.GetDim(1);
    int64_t d2 = dirShape.GetDim(2);
    if (d0 <= 0 || d1 <= 0 || d2 <= 0) {
        return false;
    }
    int64_t p01 = 0;
    if (__builtin_mul_overflow(d0, d1, &p01)) {
        return false;
    }
    int64_t total = 0;
    if (__builtin_mul_overflow(p01, d2, &total)) {
        return false;
    }
    totalOut = total;
    degOut = static_cast<int32_t>(*lmaxAttr);
    return true;
}

static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (inShape == nullptr || outShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (inShape->GetDimNum() != 4 || inShape->GetDim(3) != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* lmaxAttr = attrs->GetInt(0);
    if (lmaxAttr == nullptr || *lmaxAttr < 0 || *lmaxAttr > 4) {
        return ge::GRAPH_FAILED;
    }
    int64_t ch = (*lmaxAttr + 1) * (*lmaxAttr + 1);
    outShape->SetDimNum(4);
    outShape->SetDim(0, inShape->GetDim(0));
    outShape->SetDim(1, inShape->GetDim(1));
    outShape->SetDim(2, inShape->GetDim(2));
    outShape->SetDim(3, ch);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType inType = context->GetInputDataType(0);
    if (inType != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetInputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalPts = 0;
    int32_t degree = 0;
    if (!ExtractTotalAndDegree(
        context->GetInputShape(0)->GetStorageShape(), context->GetAttrs(), totalPts, degree)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    int64_t cap = (aivNum == 0U) ? 24 : static_cast<int64_t>(aivNum);
    if (cap > 24) {
        cap = 24;
    }
    OppDispatchPlan plan{};
    if (degree <= 2) {
        PlanDegreeLow(totalPts, degree, cap, plan);
    } else {
        PlanDegreeHigh(totalPts, degree, cap, plan);
    }
    optiling::SphericalHarmonicsYlmTilingData tiling{};
    tiling.set_totalPoints(plan.totalPts);
    tiling.set_chunkPoints(plan.chunkPts);
    tiling.set_lmax(plan.degree);
    tiling.set_pathKind(plan.modeId);
    context->SetBlockDim(plan.gridDim);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}

namespace ops {

class SphericalHarmonicsYlm : public OpDef {
public:
    explicit SphericalHarmonicsYlm(const char* name) : OpDef(name) {
        this->Input("direction").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("ylm").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("lmax").AttrType(REQUIRED).Int();
        this->SetInferShape(qiji_sh_opp::InferShape).SetInferDataType(qiji_sh_opp::InferDataType);
        this->AICore().SetTiling(qiji_sh_opp::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(SphericalHarmonicsYlm);

}
