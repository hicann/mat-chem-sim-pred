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

namespace optiling {

BEGIN_TILING_DATA_DEF(CgTensorProductTilingData)
    TILING_DATA_FIELD_DEF(int64_t, bn);
    TILING_DATA_FIELD_DEF(int32_t, w1);
    TILING_DATA_FIELD_DEF(int32_t, w2);
    TILING_DATA_FIELD_DEF(int32_t, pCnt);
    TILING_DATA_FIELD_DEF(int32_t, loRows);
    TILING_DATA_FIELD_DEF(int32_t, width);
    TILING_DATA_FIELD_DEF(int32_t, routeMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CgTensorProduct, CgTensorProductTilingData)

}

namespace qiji_cg_opp {

struct OppProblemDims {
    int64_t bn;
    int32_t w1;
    int32_t w2;
    int32_t pCnt;
    int32_t loRows;
    int32_t width;
};

struct OppDispatchPlan {
    int32_t mode;
    uint32_t cores;
};

static uint32_t ClampCoreCount(uint32_t want, int64_t hwCores, int64_t maxLimit) {
    int64_t limit = (hwCores > 0) ? hwCores : 20LL;
    if (limit > maxLimit) {
        limit = maxLimit;
    }
    if (want < 1u) {
        return 1u;
    }
    return (want > static_cast<uint32_t>(limit)) ? static_cast<uint32_t>(limit) : want;
}

static bool TryDispatchUltraSmall(
    const OppProblemDims& d, int32_t kDim, int64_t pLo, OppDispatchPlan& plan) {
    if ((d.bn | d.pCnt | kDim | d.loRows | d.width) == 1) {
        plan = {0, 1u};
        return true;
    }
    if (d.bn == 1 && pLo <= 16) {
        if (kDim == 1 || kDim == 3 || kDim == 9) {
            plan = {1, 1u};
            return true;
        }
    }
    if (d.width == 1 && d.bn <= 8 && d.pCnt <= 2) {
        if (kDim == 9 && d.loRows <= 1) {
            plan = {2, 1u};
            return true;
        }
    }
    return false;
}

static bool TryDispatchCompact(
    const OppProblemDims& d, int32_t kDim, int64_t pLo, OppDispatchPlan& plan) {
    if (d.w1 > 3 || d.w2 > 3 || d.width > 16) {
        return false;
    }
    if (TryDispatchUltraSmall(d, kDim, pLo, plan)) {
        return true;
    }
    if (d.bn <= 16 && d.pCnt <= 4 && pLo <= 24) {
        if (kDim == 3 || kDim == 9) {
            plan = {3, 1u};
            return true;
        }
    }
    if (d.bn <= 64 && d.pCnt <= 4 && kDim == 9) {
        if (pLo <= 24) {
            plan = {4, 1u};
            return true;
        }
    }
    return false;
}

static bool TryDispatchC13(
    const OppProblemDims& d, int64_t pLo, int64_t hwCores, OppDispatchPlan& plan) {
    if (d.bn > 1024 || d.w1 != 3 || d.w2 != 3) {
        return false;
    }
    if (d.pCnt > 32 || pLo > 256 || d.width > 16) {
        return false;
    }
    if (hwCores > 0 && d.bn > hwCores * 128LL) {
        return false;
    }
    const uint32_t want = static_cast<uint32_t>((d.bn + 127LL) >> 7);
    const int64_t c13Cap = (hwCores > 0 && hwCores < 10) ? hwCores : 10LL;
    plan = {5, ClampCoreCount(want, c13Cap, 10LL)};
    return true;
}

static bool TryDispatchTiled(
    const OppProblemDims& d, int64_t pLo, int64_t hwCores, OppDispatchPlan& plan) {
    if (TryDispatchC13(d, pLo, hwCores, plan)) {
        return true;
    }
    if (d.w1 != 7 || d.w2 != 7 || d.bn < 4096) {
        return false;
    }
    if (d.pCnt > 256 || d.loRows > 16 || d.width > 31) {
        return false;
    }
    const uint32_t want = static_cast<uint32_t>((d.bn + 1023LL) >> 10);
    const uint32_t blk = ClampCoreCount(want, hwCores, 24LL);
    const bool fastWindow = (blk >= 16u && d.bn >= 16384LL);
    const bool withinFast = (d.bn <= static_cast<int64_t>(blk) * 5632LL);
    plan = {(fastWindow && withinFast) ? 7 : 6, blk};
    return true;
}

static bool BuildOppPlan(const OppProblemDims& d, int64_t hwCores, OppDispatchPlan& plan) {
    plan = {8, 1u};
    if (d.bn <= 0 || d.pCnt <= 0 || d.width <= 0) {
        return true;
    }
    if (d.w1 <= 0 || d.w2 <= 0 || d.loRows <= 0) {
        return true;
    }
    int32_t kDim = 0;
    int64_t pLo = 0;
    if (__builtin_mul_overflow(d.w1, d.w2, &kDim)) {
        return false;
    }
    if (__builtin_mul_overflow(static_cast<int64_t>(d.pCnt), static_cast<int64_t>(d.loRows), &pLo)) {
        return false;
    }
    if (TryDispatchCompact(d, kDim, pLo, plan)) {
        return true;
    }
    if (TryDispatchTiled(d, pLo, hwCores, plan)) {
        return true;
    }
    const uint32_t want = static_cast<uint32_t>((d.bn + 31LL) >> 5);
    plan = {8, ClampCoreCount(want, hwCores, 24LL)};
    return true;
}

static bool ExtractOppDims(gert::TilingContext* context, OppProblemDims& dims) {
    if (context == nullptr) {
        return false;
    }
    const auto* aDesc = context->GetInputShape(0);
    const auto* bDesc = context->GetInputShape(1);
    const auto* wDesc = context->GetInputShape(2);
    const auto* outDesc = context->GetOutputShape(0);
    if (aDesc == nullptr || bDesc == nullptr || wDesc == nullptr || outDesc == nullptr) {
        return false;
    }
    const auto& aShape = aDesc->GetStorageShape();
    const auto& bShape = bDesc->GetStorageShape();
    const auto& wShape = wDesc->GetStorageShape();
    const auto& outShape = outDesc->GetStorageShape();
    if (aShape.GetDimNum() != 2 || bShape.GetDimNum() != 2) {
        return false;
    }
    if (wShape.GetDimNum() != 4 || outShape.GetDimNum() != 2) {
        return false;
    }
    dims.bn = aShape.GetDim(0);
    dims.w1 = static_cast<int32_t>(aShape.GetDim(1));
    dims.w2 = static_cast<int32_t>(bShape.GetDim(1));
    dims.pCnt = static_cast<int32_t>(wShape.GetDim(0));
    dims.loRows = static_cast<int32_t>(wShape.GetDim(1));
    dims.width = static_cast<int32_t>(outShape.GetDim(1));
    return true;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    OppProblemDims dims;
    if (!ExtractOppDims(context, dims)) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = static_cast<int64_t>(platformInfo.GetCoreNumAic());
    OppDispatchPlan plan;
    if (!BuildOppPlan(dims, coreNum, plan)) {
        return ge::GRAPH_FAILED;
    }
    optiling::CgTensorProductTilingData tiling;
    tiling.set_bn(dims.bn);
    tiling.set_w1(dims.w1);
    tiling.set_w2(dims.w2);
    tiling.set_pCnt(dims.pCnt);
    tiling.set_loRows(dims.loRows);
    tiling.set_width(dims.width);
    tiling.set_routeMode(plan.mode);

    context->SetBlockDim(plan.cores);
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = static_cast<size_t>(platformInfo.GetLibApiWorkSpaceSize());
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* aShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (aShape == nullptr || outShape == nullptr || aShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t width = -1;
    if (outShape->GetDimNum() == 2 && outShape->GetDim(1) > 0) {
        width = outShape->GetDim(1);
    }
    outShape->SetDimNum(2);
    outShape->SetDim(0, aShape->GetDim(0));
    outShape->SetDim(1, width);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

}

namespace ops {

class CgTensorProduct : public OpDef {
public:
    explicit CgTensorProduct(const char* name) : OpDef(name) {
        const char* fpInputs[3] = {"a", "b", "w"};
        for (const char* port : fpInputs) {
            this->Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("path").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("l_1").Int();
        this->Attr("l_2").Int();
        this->SetInferShape(qiji_cg_opp::InferShape).SetInferDataType(qiji_cg_opp::InferDataType);
        this->AICore().SetTiling(qiji_cg_opp::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(CgTensorProduct);

}
