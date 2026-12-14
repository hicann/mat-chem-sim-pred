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
#include "tirex_slstm_cell_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t kInputIdx = 0U;
constexpr size_t kRecurrentKernelIdx = 1U;
constexpr size_t kInitStateIdx = 3U;
constexpr size_t kOutputIdx = 0U;
constexpr size_t kFinalStateIdx = 1U;
constexpr size_t kInputRank = 3U;
constexpr size_t kRecurrentMinRank = 2U;
constexpr size_t kBatchAxis = 0U;
constexpr size_t kSeqAxis = 1U;
constexpr size_t kGateAxis = 2U;
constexpr size_t kHeadsAxis = 0U;
constexpr size_t kHeadDimAxis = 1U;
constexpr int64_t kGateDivisor = 4;
constexpr uint32_t kMinBlockDim = 1U;

inline bool IsPositiveU32(int64_t value)
{
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    return value > 0 && value <= kMaxU32;
}

inline uint32_t ComputeTirexBlockDim(uint32_t batch, uint32_t numHeads, uint32_t aivCores)
{
    const uint64_t totalGroups = static_cast<uint64_t>(batch) * static_cast<uint64_t>(numHeads);
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const uint32_t clampedGroups = (totalGroups > kMaxU32)
                                       ? std::numeric_limits<uint32_t>::max()
                                       : static_cast<uint32_t>(totalGroups);
    uint32_t blockDim = (aivCores > 0U && clampedGroups > aivCores) ? aivCores : clampedGroups;
    return (blockDim == 0U) ? kMinBlockDim : blockDim;
}
}  // namespace

namespace optiling {
static bool ExtractTirexTilingDims(const gert::TilingContext* context, TirexSlstmCellTilingData& tiling)
{
    const auto* inputShape = context->GetInputShape(kInputIdx);
    const auto* rShape = context->GetInputShape(kRecurrentKernelIdx);
    if (inputShape == nullptr || rShape == nullptr) {
        return false;
    }
    const auto& input = inputShape->GetStorageShape();
    const auto& r = rShape->GetStorageShape();
    if (input.GetDimNum() != kInputRank || r.GetDimNum() < kRecurrentMinRank) {
        return false;
    }
    const int64_t batchDim = input.GetDim(kBatchAxis);
    const int64_t seqLenDim = input.GetDim(kSeqAxis);
    const int64_t gateDim = input.GetDim(kGateAxis);
    const int64_t numHeadsDim = r.GetDim(kHeadsAxis);
    const int64_t headDimVal = r.GetDim(kHeadDimAxis);
    if (!IsPositiveU32(batchDim) || !IsPositiveU32(seqLenDim) || !IsPositiveU32(numHeadsDim) ||
        !IsPositiveU32(headDimVal)) {
        return false;
    }
    if (gateDim <= 0 || (gateDim % kGateDivisor) != 0) {
        return false;
    }
    const int64_t hiddenDimVal = gateDim / kGateDivisor;
    if (!IsPositiveU32(hiddenDimVal)) {
        return false;
    }
    tiling.set_batch(static_cast<uint32_t>(batchDim));
    tiling.set_seq_len(static_cast<uint32_t>(seqLenDim));
    tiling.set_hidden_dim(static_cast<uint32_t>(hiddenDimVal));
    tiling.set_num_heads(static_cast<uint32_t>(numHeadsDim));
    tiling.set_head_dim(static_cast<uint32_t>(headDimVal));
    return true;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* platformInfo = context->GetPlatformInfo();
    auto* rawTilingData = context->GetRawTilingData();
    if (platformInfo == nullptr || rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    TirexSlstmCellTilingData tiling;
    if (!ExtractTirexTilingDims(context, tiling)) {
        return ge::GRAPH_FAILED;
    }
    if (rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t blockDim = ComputeTirexBlockDim(
        tiling.get_batch(), tiling.get_num_heads(), ascendcPlatform.GetCoreNumAiv());
    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* inputShape = context->GetInputShape(kInputIdx);
    const gert::Shape* initStateShape = context->GetInputShape(kInitStateIdx);
    gert::Shape* outputShape = context->GetOutputShape(kOutputIdx);
    gert::Shape* finalStateShape = context->GetOutputShape(kFinalStateIdx);
    if (inputShape == nullptr || initStateShape == nullptr ||
        outputShape == nullptr || finalStateShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (inputShape->GetDimNum() != kInputRank) {
        return GRAPH_FAILED;
    }
    const int64_t gateDim = inputShape->GetDim(kGateAxis);
    if (gateDim <= 0 || (gateDim % kGateDivisor) != 0) {
        return GRAPH_FAILED;
    }
    outputShape->SetDimNum(kInputRank);
    outputShape->SetDim(kBatchAxis, inputShape->GetDim(kBatchAxis));
    outputShape->SetDim(kSeqAxis, inputShape->GetDim(kSeqAxis));
    outputShape->SetDim(kGateAxis, gateDim / kGateDivisor);
    *finalStateShape = *initStateShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(kInputIdx);
    const auto stateDataType = context->GetInputDataType(kInitStateIdx);
    context->SetOutputDataType(kOutputIdx, inputDataType);
    context->SetOutputDataType(kFinalStateIdx, stateDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
static void ConfigureRequiredFloatNdPort(OpParamDef& port)
{
    port.ParamType(REQUIRED);
    port.DataType({ge::DT_FLOAT});
    port.Format({ge::FORMAT_ND});
    port.UnknownShapeFormat({ge::FORMAT_ND});
}

class TirexSlstmCell : public OpDef {
public:
    explicit TirexSlstmCell(const char* name) : OpDef(name)
    {
        ConfigureRequiredFloatNdPort(this->Input("input"));
        ConfigureRequiredFloatNdPort(this->Input("recurrent_kernel"));
        ConfigureRequiredFloatNdPort(this->Input("bias"));
        ConfigureRequiredFloatNdPort(this->Input("initial_state"));
        ConfigureRequiredFloatNdPort(this->Output("output"));
        ConfigureRequiredFloatNdPort(this->Output("final_state"));

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(TirexSlstmCell);
}  // namespace ops
