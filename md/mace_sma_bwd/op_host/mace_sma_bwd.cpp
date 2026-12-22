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
#include <memory>
#include <vector>

#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mace_sma_bwd.h"
#include "aclnn_mace_sma_bwd_edge.h"
#include "aclnn_mace_sma_bwd_sender.h"

#ifdef ACLNN_WITH_BINARY
#include "MaceSmaBwd_op_resource.h"
#include "aclnn/opdev/op_dfx.h"
#endif

namespace
{
constexpr int64_t kNumU = 96;
constexpr int64_t kNumL = 16;
constexpr int64_t kWeightStride = 384;
constexpr int64_t kOutDim = 1536;
constexpr int64_t kMaxNodes = 500000;
constexpr uint64_t kWorkspaceAlign = 64U;

struct PhaseWorkspace
{
    uint64_t edgeOffset;
    uint64_t edgeSize;
    uint64_t senderOffset;
    uint64_t senderSize;
    uint64_t totalSize;
};

uint64_t AlignUp(uint64_t size) { return (size + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign; }

std::vector<int64_t> Dims(const aclTensor* tensor)
{
    if (tensor == nullptr) return {};
    int64_t* rawDims = nullptr;
    uint64_t count = 0;
    const aclnnStatus status = aclGetStorageShape(tensor, &rawDims, &count);
    // CWE-401 fix: guard ACL-owned metadata before vector allocation can throw.
    const std::unique_ptr<int64_t[]> dims(rawDims);
    if (status != ACL_SUCCESS || dims == nullptr) return {};
    try
    {
        return std::vector<int64_t>(dims.get(), dims.get() + count);
    }
    catch (...)
    {
        // CWE-755 fix: turn metadata allocation failure into validation failure.
        return {};
    }
}

bool IsType(const aclTensor* tensor, aclDataType expected)
{
    aclDataType actual = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &actual) == ACL_SUCCESS && actual == expected;
}

bool Check2D(const aclTensor* tensor, int64_t rows, int64_t width, aclDataType dtype)
{
    const auto dims = Dims(tensor);
    return dims.size() == 2U && dims[0] == rows && dims[1] == width && IsType(tensor, dtype);
}

bool IsVector(const aclTensor* tensor, int64_t expected)
{
    const auto dims = Dims(tensor);
    return dims.size() == 1U && dims[0] == expected && IsType(tensor, ACL_INT32);
}

bool ValidateDenseInputs(const aclTensor* gradOut, const aclTensor* nodeFeats, const aclTensor* edgeAttrs,
                         const aclTensor* tpWeights, int64_t n, int64_t e)
{
    return Check2D(gradOut, n, kOutDim, ACL_FLOAT) && Check2D(nodeFeats, n, kNumU, ACL_FLOAT) &&
           Check2D(edgeAttrs, e, kNumL, ACL_FLOAT) && Check2D(tpWeights, e, kWeightStride, ACL_FLOAT);
}

bool ValidateCsrInputs(const aclTensor* offsets, const aclTensor* csrE, const aclTensor* csrSnd,
                       const aclTensor* sndOffsets, const aclTensor* sndE, int64_t n, int64_t e)
{
    return IsVector(offsets, n + 1) && IsVector(csrE, e) && IsVector(csrSnd, e) && IsVector(sndOffsets, n + 1) &&
           IsVector(sndE, e);
}

bool ValidatePermutationAndOutputs(const aclTensor* invPerm, const aclTensor* gradNodeFeats, const aclTensor* gradW,
                                   const aclTensor* gradY, int64_t n, int64_t e)
{
    return IsVector(invPerm, kOutDim) && Check2D(gradNodeFeats, n, kNumU, ACL_FLOAT) &&
           Check2D(gradW, e, kWeightStride, ACL_FLOAT) && Check2D(gradY, e, kNumL, ACL_FLOAT);
}

bool Validate(const aclTensor* gradOut, const aclTensor* nodeFeats, const aclTensor* edgeAttrs,
              const aclTensor* tpWeights, const aclTensor* offsets, const aclTensor* csrE, const aclTensor* csrSnd,
              const aclTensor* sndOffsets, const aclTensor* sndE, const aclTensor* invPerm,
              const aclTensor* gradNodeFeats, const aclTensor* gradW, const aclTensor* gradY, int64_t& n, int64_t& e)
{
    const auto nDims = Dims(nodeFeats);
    const auto eDims = Dims(edgeAttrs);
    if (nDims.size() != 2U || eDims.size() != 2U) return false;
    n = nDims[0];
    e = eDims[0];
    if (n < 0 || n > kMaxNodes || e < 0 || e > INT32_MAX) return false;
    return ValidateDenseInputs(gradOut, nodeFeats, edgeAttrs, tpWeights, n, e) &&
           ValidateCsrInputs(offsets, csrE, csrSnd, sndOffsets, sndE, n, e) &&
           ValidatePermutationAndOutputs(invPerm, gradNodeFeats, gradW, gradY, n, e);
}

aclTensor* CreateGxe(int64_t e, void* data)
{
    const int64_t dims[] = {e, kNumU};
    const int64_t strides[] = {kNumU, 1};
    return aclCreateTensor(dims, 2, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 2, data);
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        const aclTensor* gxe, PhaseWorkspace& layout, aclOpExecutor** edgeExecutor,
                        aclOpExecutor** senderExecutor)
{
    aclnnStatus status =
        aclnnMaceSmaBwdEdgeGetWorkspaceSize(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6],
                                            inputs[9], outputs[1], gxe, outputs[2], &layout.edgeSize, edgeExecutor);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceSmaBwdSenderGetWorkspaceSize(gxe, inputs[7], inputs[8], outputs[0], &layout.senderSize,
                                                   senderExecutor);
    if (status != ACL_SUCCESS)
    {
        (void)aclDestroyAclOpExecutor(*edgeExecutor);
        *edgeExecutor = nullptr;
        return status;
    }
    return ACL_SUCCESS;
}

aclnnStatus LayoutWorkspace(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                            int64_t e, void* gxeData, PhaseWorkspace& layout, aclTensor** gxeTensor,
                            aclOpExecutor** edgeExecutor, aclOpExecutor** senderExecutor)
{
    *gxeTensor = CreateGxe(e, gxeData);
    if (*gxeTensor == nullptr) return ACL_ERROR_INVALID_PARAM;
    layout = {};
    const aclnnStatus status = QueryPhases(inputs, outputs, *gxeTensor, layout, edgeExecutor, senderExecutor);
    if (status != ACL_SUCCESS) return status;
    const uint64_t gxeBytes = static_cast<uint64_t>(e) * kNumU * sizeof(float);
    layout.edgeOffset = AlignUp(gxeBytes);
    layout.senderOffset = layout.edgeOffset + AlignUp(layout.edgeSize);
    layout.totalSize = layout.senderOffset + layout.senderSize;
    return ACL_SUCCESS;
}

void* PhaseAddress(void* workspace, uint64_t offset, uint64_t size)
{
    return size == 0U ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}
}  // namespace

aclnnStatus aclnnMaceSmaBwdGetWorkspaceSize(const aclTensor* gradOut, const aclTensor* nodeFeats,
                                            const aclTensor* edgeAttrs, const aclTensor* tpWeights,
                                            const aclTensor* offsets, const aclTensor* csrE, const aclTensor* csrSnd,
                                            const aclTensor* sndOffsets, const aclTensor* sndE,
                                            const aclTensor* invPerm, const aclTensor* gradNodeFeats,
                                            const aclTensor* gradW, const aclTensor* gradY, uint64_t* workspaceSize,
                                            aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    int64_t n = 0;
    int64_t e = 0;
    if (!Validate(gradOut, nodeFeats, edgeAttrs, tpWeights, offsets, csrE, csrSnd, sndOffsets, sndE, invPerm,
                  gradNodeFeats, gradW, gradY, n, e))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId = op::GenOpTypeId("MaceSmaBwd", MaceSmaBwd_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMaceSmaBwd");
    if (publicExecutor.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    auto& publicInputs = publicExecutor->GetInputTensors();
    auto& publicOutputs = publicExecutor->GetOutputTensors();
    publicInputs = {gradOut, nodeFeats, edgeAttrs, tpWeights, offsets, csrE, csrSnd, sndOffsets, sndE, invPerm};
    publicOutputs = {gradNodeFeats, gradW, gradY};
    PhaseWorkspace layout{};
    aclTensor* gxe = nullptr;
    aclOpExecutor* edgeExecutor = nullptr;
    aclOpExecutor* senderExecutor = nullptr;
    void* queryAddress = nullptr;
    if (aclGetRawTensorAddr(gradW, &queryAddress) != ACL_SUCCESS) return ACL_ERROR_INVALID_PARAM;
    aclnnStatus status =
        LayoutWorkspace(publicInputs, publicOutputs, e, queryAddress, layout, &gxe, &edgeExecutor, &senderExecutor);
    if (edgeExecutor != nullptr) (void)aclDestroyAclOpExecutor(edgeExecutor);
    if (senderExecutor != nullptr) (void)aclDestroyAclOpExecutor(senderExecutor);
    if (gxe != nullptr) (void)aclDestroyTensor(gxe);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = layout.totalSize;
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMaceSmaBwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    if (inputs.size() != 10U || outputs.size() != 3U) return ACL_ERROR_INVALID_PARAM;
    int64_t n = 0;
    int64_t e = 0;
    if (!Validate(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7], inputs[8],
                  inputs[9], outputs[0], outputs[1], outputs[2], n, e))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout{};
    aclTensor* gxe = nullptr;
    aclOpExecutor* edgeExecutor = nullptr;
    aclOpExecutor* senderExecutor = nullptr;
    aclnnStatus status = LayoutWorkspace(inputs, outputs, e, workspace, layout, &gxe, &edgeExecutor, &senderExecutor);
    if (status == ACL_SUCCESS && (workspaceSize < layout.totalSize || (workspace == nullptr && layout.totalSize != 0U)))
    {
        status = ACL_ERROR_INVALID_PARAM;
    }
    if (status == ACL_SUCCESS)
    {
        status = aclnnMaceSmaBwdEdge(PhaseAddress(workspace, layout.edgeOffset, layout.edgeSize), layout.edgeSize,
                                     edgeExecutor, stream);
    }
    if (status == ACL_SUCCESS)
    {
        status = aclnnMaceSmaBwdSender(PhaseAddress(workspace, layout.senderOffset, layout.senderSize),
                                       layout.senderSize, senderExecutor, stream);
    }
    if (edgeExecutor != nullptr) (void)aclDestroyAclOpExecutor(edgeExecutor);
    if (senderExecutor != nullptr) (void)aclDestroyAclOpExecutor(senderExecutor);
    if (gxe != nullptr) (void)aclDestroyTensor(gxe);
    return status;
}
