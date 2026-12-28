/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NeighborListPbcFixedKTilingData)
TILING_DATA_FIELD_DEF(int64_t, numBatches);
TILING_DATA_FIELD_DEF(int64_t, numAtoms);
TILING_DATA_FIELD_DEF(int64_t, topK);
TILING_DATA_FIELD_DEF(float, rCut);
TILING_DATA_FIELD_DEF(int32_t, gridChunks);
TILING_DATA_FIELD_DEF(uint32_t, regime);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NeighborListPbcFixedK, NeighborListPbcFixedKTilingData)
}

namespace qiji_nl_opp {

struct OppPlanResult {
    uint32_t regime;
    uint32_t block_dim;
    int32_t grid_chunks;
    size_t workspace_bytes;
};

static inline int64_t BoundI64(int64_t v, int64_t lo, int64_t hi) {
    if (v < lo) {
        return lo;
    }
    return (v > hi) ? hi : v;
}

static inline bool MulChecked(uint64_t lhs, uint64_t rhs, uint64_t& res) {
    return !__builtin_mul_overflow(lhs, rhs, &res);
}

static inline bool CalcSpatialGridWs(
    int64_t n_atoms, int64_t workers, int32_t chunks, size_t& out_bytes) {
    if (n_atoms <= 0 || workers == 0 || workers < 0 || chunks <= 0) {
        out_bytes = 0u;
        return false;
    }
    int64_t per_w = (workers == 0) ? 0 : ((n_atoms + workers - 1) / workers);
    int64_t n_al = ((n_atoms + 31) & ~int64_t(31)) + 4096;
    int64_t def_cap = (per_w * 2 > 2048) ? (per_w * 2) : 2048;
    uint64_t u_w = static_cast<uint64_t>(workers);
    uint64_t u_c = static_cast<uint64_t>(chunks);
    uint64_t p0 = 0;
    uint64_t p1 = 0;
    uint64_t p2 = 0;
    uint64_t p3 = 0;
    uint64_t p4 = 0;
    if (!MulChecked(u_w, u_c, p0) || !MulChecked(p0, 64ULL, p1)) {
        return false;
    }
    if (!MulChecked(static_cast<uint64_t>(n_al), 9ULL, p2)) {
        return false;
    }
    if (!MulChecked(static_cast<uint64_t>(def_cap), 3ULL, p3) || !MulChecked(u_w, p3, p4)) {
        return false;
    }
    uint64_t base_words = 36896ULL + u_w * 8ULL;
    uint64_t all_words = p1 + p2 + base_words + p4;
    uint64_t byte_cnt = 0;
    if (!MulChecked(all_words, sizeof(uint32_t), byte_cnt)) {
        return false;
    }
    out_bytes = static_cast<size_t>(byte_cnt);
    return true;
}

static inline void SelectOppSmallRegime(
    int64_t b, int64_t n, int64_t k, int64_t die_aic, int64_t die_aiv, OppPlanResult& plan) {
    if (n <= 1) {
        bool unit = (b == 1) && (k <= 64);
        plan.regime = unit ? 0u : 1u;
        plan.block_dim = static_cast<uint32_t>(unit ? 1 : BoundI64((b + 63) / 64, 1, die_aic));
        return;
    }
    if (b <= die_aiv && n * k <= 4096) {
        if (b == 1) {
            bool small = (n <= 8);
            plan.regime = small ? 2u : 3u;
            plan.block_dim = static_cast<uint32_t>(small ? 1 : ((die_aic >= 2) ? 2 : 1));
            return;
        }
        plan.regime = 4u;
        plan.block_dim = static_cast<uint32_t>((b + 1) / 2);
        return;
    }
    int64_t w = BoundI64(b, 1, die_aiv);
    plan.regime = 5u;
    plan.block_dim = static_cast<uint32_t>((w + 1) / 2);
}

static inline bool SelectOppRegime(
    int64_t b, int64_t n, int64_t k, int64_t aic_cores, OppPlanResult& plan) {
    plan.regime = 0u;
    plan.block_dim = 1u;
    plan.grid_chunks = 1;
    plan.workspace_bytes = 0u;
    int64_t active_aic = (aic_cores > 0) ? aic_cores : 1;
    int64_t die_aic = (active_aic > 10) ? 10 : active_aic;
    int64_t die_aiv = die_aic * 2;
    int64_t chip_aiv = active_aic * 2;
    if (n <= 16) {
        SelectOppSmallRegime(b, n, k, die_aic, die_aiv, plan);
        return true;
    }
    if (n <= 128) {
        if (b * n <= 128) {
            int64_t rtile = (k >= 64) ? 4 : 6;
            int64_t cap = (die_aiv >= 40) ? (die_aiv / 2) : die_aiv;
            int64_t w = BoundI64(b * ((n + rtile - 1) / rtile), 1, cap);
            plan.regime = 6u;
            plan.block_dim = static_cast<uint32_t>((w + 1) / 2);
            return true;
        }
        int64_t w = BoundI64(b * ((n + 1) / 2), 2, chip_aiv);
        plan.regime = 7u;
        plan.block_dim = static_cast<uint32_t>((w + 1) / 2);
        return true;
    }
    if (n <= 2048) {
        int64_t w = BoundI64(b * n, 1, die_aiv);
        plan.regime = 8u;
        plan.block_dim = static_cast<uint32_t>((w + 1) / 2);
        return true;
    }
    int64_t gw = BoundI64(chip_aiv, 2, 40) & ~int64_t(1);
    int64_t apw = (n + gw - 1) / gw;
    int32_t ck = static_cast<int32_t>((apw + 3071) / 3072);
    plan.regime = 9u;
    plan.block_dim = static_cast<uint32_t>(gw / 2);
    plan.grid_chunks = (ck < 1) ? 1 : ck;
    return CalcSpatialGridWs(n, gw, plan.grid_chunks, plan.workspace_bytes);
}

struct OppValidatedInput {
    int64_t b;
    int64_t n;
    int64_t k;
    float r_cut;
};

static bool ExtractOppInputs(gert::TilingContext* context, OppValidatedInput& out) {
    if (context == nullptr) {
        return false;
    }
    const gert::StorageShape* pos_shape = context->GetInputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (pos_shape == nullptr || attrs == nullptr) {
        return false;
    }
    const gert::Shape& sp = pos_shape->GetStorageShape();
    if (sp.GetDimNum() != 3 || sp.GetDim(2) != 3) {
        return false;
    }
    const float* rcut_ptr = attrs->GetFloat(0);
    const int64_t* k_ptr = attrs->GetInt(1);
    if (rcut_ptr == nullptr || k_ptr == nullptr) {
        return false;
    }
    out.b = sp.GetDim(0);
    out.n = sp.GetDim(1);
    out.k = *k_ptr;
    out.r_cut = *rcut_ptr;
    if (out.b <= 0 || out.n <= 0 || out.k <= 0 || out.k > 128) {
        return false;
    }
    return out.r_cut > 0.0f;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    OppValidatedInput in;
    if (!ExtractOppInputs(context, in)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendc_plat(context->GetPlatformInfo());
    int64_t aic_num = static_cast<int64_t>(ascendc_plat.GetCoreNumAic());
    OppPlanResult plan;
    if (!SelectOppRegime(in.b, in.n, in.k, aic_num, plan)) {
        return ge::GRAPH_FAILED;
    }
    optiling::NeighborListPbcFixedKTilingData tiling;
    tiling.set_numBatches(in.b);
    tiling.set_numAtoms(in.n);
    tiling.set_topK(in.k);
    tiling.set_rCut(in.r_cut);
    tiling.set_gridChunks(plan.grid_chunks);
    tiling.set_regime(plan.regime);
    context->SetBlockDim(plan.block_dim);
    size_t* ws_sizes = context->GetWorkspaceSizes(1);
    if (ws_sizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ws_sizes[0] = plan.workspace_bytes + static_cast<size_t>(ascendc_plat.GetLibApiWorkSpaceSize());
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* pos_shape = context->GetInputShape(0);
    const gert::Shape* box_shape = context->GetInputShape(1);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (pos_shape == nullptr || box_shape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (pos_shape->GetDimNum() != 3 || box_shape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* k_ptr = attrs->GetInt(1);
    if (k_ptr == nullptr || *k_ptr <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t b = pos_shape->GetDim(0);
    int64_t n = pos_shape->GetDim(1);
    int64_t k = *k_ptr;
    gert::Shape* idx_shape = context->GetOutputShape(0);
    gert::Shape* dist_shape = context->GetOutputShape(1);
    gert::Shape* num_shape = context->GetOutputShape(2);
    if (idx_shape == nullptr || dist_shape == nullptr || num_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    idx_shape->SetDimNum(3);
    idx_shape->SetDim(0, b);
    idx_shape->SetDim(1, n);
    idx_shape->SetDim(2, k);
    dist_shape->SetDimNum(3);
    dist_shape->SetDim(0, b);
    dist_shape->SetDim(1, n);
    dist_shape->SetDim(2, k);
    num_shape->SetDimNum(2);
    num_shape->SetDim(0, b);
    num_shape->SetDim(1, n);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}

namespace ops {
class NeighborListPbcFixedK : public OpDef {
public:
    explicit NeighborListPbcFixedK(const char* name) : OpDef(name) {
        const char* fpIns[2] = {"pos", "box"};
        for (const char* pName : fpIns) {
            this->Input(pName).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        this->Output("idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("dist").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("num").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("r_cut").Float();
        this->Attr("k").Int();
        this->SetInferShape(qiji_nl_opp::InferShape).SetInferDataType(qiji_nl_opp::InferDataType);
        this->AICore().SetTiling(qiji_nl_opp::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(NeighborListPbcFixedK);
}
