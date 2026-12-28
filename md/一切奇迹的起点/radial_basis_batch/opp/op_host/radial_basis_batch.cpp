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
#include <vector>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RadialBasisBatchTilingData)
TILING_DATA_FIELD_DEF(uint32_t, dispatchMode);
TILING_DATA_FIELD_DEF(uint32_t, reservedPad);
TILING_DATA_FIELD_DEF(uint64_t, totalEdges);
TILING_DATA_FIELD_DEF(uint64_t, metaWord);
TILING_DATA_FIELD_DEF(float, rMin);
TILING_DATA_FIELD_DEF(float, rCut);
TILING_DATA_FIELD_DEF(float, scaleParam);
TILING_DATA_FIELD_DEF(float, cScaleParam);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RadialBasisBatch, RadialBasisBatchTilingData)

}

namespace qiji_rb_opp {

struct OppRbPlanInput {
    uint64_t edges;
    uint32_t aivCores;
    int32_t nb;
    int32_t order;
    int32_t fp16Flag;
    float rCut;
    float rMin;
};

struct OppRbPlanResult {
    uint32_t mode;
    uint32_t blocks;
    uint64_t meta;
    float scaleA;
    float scaleB;
};

static bool ReadOppRbAttrs(const gert::RuntimeAttrs* attrs, OppRbPlanInput& out)
{
    const float* rcPtr = attrs->GetAttrPointer<float>(0);
    const float* rminPtr = attrs->GetAttrPointer<float>(1);
    const int64_t* nbPtr = attrs->GetAttrPointer<int64_t>(2);
    const int64_t* pPtr = attrs->GetAttrPointer<int64_t>(3);
    if (rcPtr == nullptr || rminPtr == nullptr || nbPtr == nullptr || pPtr == nullptr) {
        return false;
    }
    if (*nbPtr < 1 || *nbPtr > 16 || *pPtr < 1 || *pPtr > 64) {
        return false;
    }
    out.nb = static_cast<int32_t>(*nbPtr);
    out.order = static_cast<int32_t>(*pPtr);
    out.rCut = *rcPtr;
    out.rMin = *rminPtr;
    return (out.rCut > 0.0f) && (out.rCut > out.rMin);
}

static bool ComputeOppEdgeProduct(const gert::Shape& s, uint64_t& prodOut)
{
    uint64_t prod = 1ULL;
    for (size_t i = 0U; i < s.GetDimNum(); ++i) {
        const int64_t dim = s.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        if (__builtin_mul_overflow(prod, static_cast<uint64_t>(dim), &prod)) {
            return false;
        }
    }
    prodOut = prod;
    return prod > 0ULL;
}

static bool ExtractOppRbContext(gert::TilingContext* ctx, OppRbPlanInput& out)
{
    if (ctx == nullptr) {
        return false;
    }
    const gert::StorageShape* dShape = ctx->GetInputShape(0);
    const gert::CompileTimeTensorDesc* dDesc = ctx->GetInputDesc(0);
    const gert::RuntimeAttrs* attrs = ctx->GetAttrs();
    if (dShape == nullptr || dDesc == nullptr || attrs == nullptr) {
        return false;
    }
    const ge::DataType dt = dDesc->GetDataType();
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16) {
        return false;
    }
    if (!ReadOppRbAttrs(attrs, out) || !ComputeOppEdgeProduct(dShape->GetStorageShape(), out.edges)) {
        return false;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    out.aivCores = (cores > 0U) ? cores : 1U;
    out.fp16Flag = (dt == ge::DT_FLOAT16) ? 1 : 0;
    return true;
}

static bool ComputeOppChunkFit(
    uint64_t edges,
    uint32_t cores,
    uint64_t seedChunk,
    uint64_t roundMask,
    uint32_t& blkOut,
    uint64_t& chunkOut)
{
    if (cores == 0U || seedChunk == 0ULL) {
        return false;
    }
    uint64_t perBlk = seedChunk;
    uint32_t blks = static_cast<uint32_t>((edges + perBlk - 1ULL) / perBlk);
    if (blks > cores) {
        blks = cores;
        const uint64_t raw = (edges + static_cast<uint64_t>(blks) - 1ULL) / static_cast<uint64_t>(blks);
        perBlk = (raw + roundMask) & (~roundMask);
    }
    if (blks == 0U || perBlk > 256ULL) {
        return false;
    }
    blkOut = blks;
    chunkOut = perBlk;
    return true;
}

static bool PickOppTinyLeafMode(const OppRbPlanInput& in, OppRbPlanResult& res)
{
    if (in.fp16Flag != 0) {
        return false;
    }
    const uint64_t ordBits = static_cast<uint64_t>(static_cast<uint32_t>(in.order));
    if (in.nb == 1 && in.edges <= 512ULL) {
        res.mode = 1U;
        res.blocks = 1U;
        res.meta = in.edges | (ordBits << 32);
        return true;
    }
    if (in.nb == 2 && in.edges <= 64ULL) {
        res.mode = 2U;
        res.blocks = 1U;
        res.meta = in.edges | (ordBits << 32);
        return true;
    }
    if (in.nb == 8 && in.edges <= 64ULL) {
        res.mode = 3U;
        res.blocks = 1U;
        res.meta = in.edges | (ordBits << 32);
        return true;
    }
    return false;
}

static bool PickOppMedAndWideF32Mode(const OppRbPlanInput& in, OppRbPlanResult& res)
{
    if (in.fp16Flag != 0) {
        return false;
    }
    const uint64_t ordBits = static_cast<uint64_t>(static_cast<uint32_t>(in.order));
    const uint64_t nbBits = static_cast<uint64_t>(static_cast<uint32_t>(in.nb));
    if (in.nb == 8 && in.edges <= 2048ULL) {
        uint32_t blks = 1U;
        uint64_t chunk = 64ULL;
        if (ComputeOppChunkFit(in.edges, in.aivCores, 64ULL, 15ULL, blks, chunk)) {
            res.mode = 4U;
            res.blocks = blks;
            res.meta = in.edges | (chunk << 32) | (ordBits << 48);
            return true;
        }
    }
    if (in.nb >= 9 && in.nb <= 16 && in.edges <= 4096ULL) {
        uint32_t blks = 1U;
        uint64_t chunk = in.edges;
        const uint64_t seed = (in.edges <= 512ULL) ? 64ULL : 128ULL;
        if (in.edges <= 64ULL || ComputeOppChunkFit(in.edges, in.aivCores, seed, 7ULL, blks, chunk)) {
            res.mode = 5U;
            res.blocks = blks;
            res.meta = in.edges | (chunk << 32) | (nbBits << 48) | (ordBits << 56);
            return true;
        }
    }
    return false;
}

static bool PickOppWideOrStreamMode(const OppRbPlanInput& in, OppRbPlanResult& res)
{
    const uint64_t ordBits = static_cast<uint64_t>(static_cast<uint32_t>(in.order));
    if (in.fp16Flag != 0 && in.nb == 16 && in.edges <= 4096ULL) {
        uint32_t blks = 1U;
        uint64_t chunk = in.edges;
        if (in.edges <= 64ULL || ComputeOppChunkFit(in.edges, in.aivCores, 64ULL, 15ULL, blks, chunk)) {
            res.mode = 6U;
            res.blocks = blks;
            res.meta = in.edges | (chunk << 32) | (ordBits << 48);
            return true;
        }
        return false;
    }
    if (in.fp16Flag == 0 && in.nb == 8) {
        const uint64_t chunks = (in.edges + 15ULL) >> 4;
        uint32_t blks = (chunks < static_cast<uint64_t>(in.aivCores)) ? static_cast<uint32_t>(chunks) : in.aivCores;
        if (blks == 0U) {
            return false;
        }
        const uint64_t qChunks = chunks / static_cast<uint64_t>(blks);
        const uint64_t rCores = chunks % static_cast<uint64_t>(blks);
        res.mode = 7U;
        res.blocks = blks;
        res.meta = (qChunks << 20) | (rCores << 4) | (ordBits & 0xFULL);
        return true;
    }
    return false;
}

static bool BuildOppGeneralFallback(
    const OppRbPlanInput& in,
    double invSpan,
    double generalScale,
    OppRbPlanResult& res)
{
    const uint64_t chunks = (in.edges + 15ULL) >> 4;
    uint32_t blks = 1U;
    if (in.edges > 64ULL) {
        uint64_t want = (in.edges + 63ULL) >> 6;
        if (want > static_cast<uint64_t>(in.aivCores)) {
            want = static_cast<uint64_t>(in.aivCores);
        }
        if (want > chunks) {
            want = chunks;
        }
        blks = static_cast<uint32_t>((want > 0ULL) ? want : 1ULL);
    }
    if (blks == 0U) {
        return false;
    }
    const uint64_t qChunks = chunks / static_cast<uint64_t>(blks);
    const uint64_t rCores = chunks % static_cast<uint64_t>(blks);
    res.mode = 8U;
    res.blocks = blks;
    res.meta = (qChunks << 32) |
               ((rCores & 0xFFFULL) << 20) |
               ((static_cast<uint64_t>(in.fp16Flag) & 0xFULL) << 16) |
               ((static_cast<uint64_t>(in.order) & 0xFFULL) << 8) |
               (static_cast<uint64_t>(in.nb) & 0xFFULL);
    res.scaleA = static_cast<float>(invSpan);
    res.scaleB = static_cast<float>(generalScale);
    return true;
}

static bool BuildOppRbPlan(const OppRbPlanInput& in, OppRbPlanResult& res)
{
    const double rc = static_cast<double>(in.rCut);
    const double span = rc - static_cast<double>(in.rMin);
    if (span <= 0.0 || rc <= 0.0) {
        return false;
    }
    const double invSpan = 1.0 / span;
    const double invRc = 1.0 / rc;
    double invRcP = 1.0;
    double ratioP = 1.0;
    const double ratio = span * invRc;
    for (int32_t k = 0; k < in.order; ++k) {
        invRcP *= invRc;
        ratioP *= ratio;
    }
    constexpr double kPi = 3.14159265358979323846;
    const double sgn = ((in.order & 1) != 0) ? -1.0 : 1.0;
    const double pref = 0.5 * std::sqrt(2.0 * invSpan) * kPi * invSpan;
    const bool validOrd = (in.order == 4) || (in.order == 5);
    const bool validBox = (span >= 1.0e-2 && span <= 1.0e2) && (rc >= 1.0e-2 && rc <= 1.0e2);

    if (validOrd && validBox) {
        res.scaleA = static_cast<float>(invSpan * invSpan);
        res.scaleB = static_cast<float>(sgn * invRcP * pref);
        if (PickOppTinyLeafMode(in, res) ||
            PickOppMedAndWideF32Mode(in, res) ||
            PickOppWideOrStreamMode(in, res)) {
            return true;
        }
    }
    return BuildOppGeneralFallback(in, invSpan, sgn * ratioP * pref, res);
}

}

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    qiji_rb_opp::OppRbPlanInput planIn;
    qiji_rb_opp::OppRbPlanResult planOut;
    if (!qiji_rb_opp::ExtractOppRbContext(context, planIn)) {
        return ge::GRAPH_FAILED;
    }
    if (!qiji_rb_opp::BuildOppRbPlan(planIn, planOut)) {
        return ge::GRAPH_FAILED;
    }
    RadialBasisBatchTilingData tiling;
    tiling.set_dispatchMode(planOut.mode);
    tiling.set_reservedPad(0U);
    tiling.set_totalEdges(planIn.edges);
    tiling.set_metaWord(planOut.meta);
    tiling.set_rMin(planIn.rMin);
    tiling.set_rCut(planIn.rCut);
    tiling.set_scaleParam(planOut.scaleA);
    tiling.set_cScaleParam(planOut.scaleB);

    context->SetBlockDim(planOut.blocks);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0U;
    }
    return ge::GRAPH_SUCCESS;
}

}

namespace ge {

static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* dShape = context->GetInputShape(0);
    gert::Shape* rbfShape = context->GetOutputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (dShape == nullptr || rbfShape == nullptr || attrs == nullptr) {
        return GRAPH_FAILED;
    }
    const int64_t* nbPtr = attrs->GetAttrPointer<int64_t>(2);
    if (nbPtr == nullptr || *nbPtr <= 0) {
        return GRAPH_FAILED;
    }
    const size_t rank = dShape->GetDimNum();
    rbfShape->SetDimNum(rank + 1U);
    for (size_t i = 0U; i < rank; ++i) {
        rbfShape->SetDim(i, dShape->GetDim(i));
    }
    rbfShape->SetDim(rank, *nbPtr);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const DataType dType = context->GetInputDataType(0);
    if (dType != DT_FLOAT && dType != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, dType);
    return GRAPH_SUCCESS;
}

}

namespace ops {

class RadialBasisBatch : public OpDef {
public:
    explicit RadialBasisBatch(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpTypes = {ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::vector<ge::DataType> idxTypes = {ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::Format> ndPair = {ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("d").ParamType(REQUIRED).DataType(fpTypes).Format(ndPair).UnknownShapeFormat(ndPair);
        this->Input("idx").ParamType(REQUIRED).DataType(idxTypes).Format(ndPair).UnknownShapeFormat(ndPair);
        this->Output("rbf").ParamType(REQUIRED).DataType(fpTypes).Format(ndPair).UnknownShapeFormat(ndPair);
        this->Attr("r_c").Float();
        this->Attr("r_min").Float();
        this->Attr("n_b").Int();
        this->Attr("p").Int();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(RadialBasisBatch);

}
