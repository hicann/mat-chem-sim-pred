/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../common/mattergen_acl_smoke_utils.h"
#if __has_include("aclnn_mattergen_ragged_dense_scatter.h")
#include "aclnn_mattergen_ragged_dense_scatter.h"
#else
#include "op_host/mattergen_ragged_dense_scatter_host.h"
#endif

namespace
{
using namespace mattergen_smoke;

constexpr int64_t kEdges = 2;
constexpr int64_t kKmax = 4;
constexpr int64_t kCols = 3;
constexpr int64_t kRows = 6;

struct NormalTensors
{
    DeviceBuffer src;
    DeviceBuffer edge;
    DeviceBuffer slot;
    DeviceBuffer out;
    TensorHandle srcT;
    TensorHandle edgeT;
    TensorHandle slotT;
    TensorHandle outT;
    std::vector<float> expected;
};

bool InitializeNormal(NormalTensors& tensors)
{
    std::vector<float> src(kRows * kCols);
    for (size_t i = 0; i < src.size(); ++i)
    {
        src[i] = static_cast<float>(static_cast<int>(i) - 7) * 0.25F;
    }
    const std::vector<int64_t> flat{0, 1, 2, 5, 6, 7};
    std::vector<int64_t> edge(kRows);
    std::vector<int64_t> slot(kRows);
    for (size_t row = 0; row < flat.size(); ++row)
    {
        edge[row] = flat[row] / kKmax;
        slot[row] = flat[row] % kKmax;
    }
    if (!Upload(tensors.src, src, src.size()) || !Upload(tensors.edge, edge, edge.size()) ||
        !Upload(tensors.slot, slot, slot.size()) ||
        !Allocate(tensors.out, static_cast<size_t>(kEdges * kKmax * kCols) * sizeof(float)))
    {
        return false;
    }
    tensors.srcT.ptr = CreateTensor({kRows, kCols}, ACL_FLOAT, tensors.src.ptr);
    tensors.edgeT.ptr = CreateTensor({kRows}, ACL_INT64, tensors.edge.ptr);
    tensors.slotT.ptr = CreateTensor({kRows}, ACL_INT64, tensors.slot.ptr);
    tensors.outT.ptr = CreateTensor({kEdges, kKmax, kCols}, ACL_FLOAT, tensors.out.ptr);
    if (tensors.srcT.ptr == nullptr || tensors.edgeT.ptr == nullptr || tensors.slotT.ptr == nullptr ||
        tensors.outT.ptr == nullptr)
    {
        return false;
    }
    tensors.expected.assign(static_cast<size_t>(kEdges * kKmax * kCols), 0.0F);
    for (size_t row = 0; row < flat.size(); ++row)
    {
        for (int64_t col = 0; col < kCols; ++col)
        {
            tensors.expected[static_cast<size_t>(flat[row] * kCols + col)] = src[row * kCols + col];
        }
    }
    return true;
}

bool RejectInvalidMetadata(NormalTensors& tensors)
{
    uint64_t size = 0U;
    ExecutorHandle executor;
    const auto call = [&](const aclTensor* src, const aclTensor* edge, const aclTensor* slot, int64_t edges,
                          int64_t kmax, const aclTensor* out) {
        return aclnnMattergenRaggedDenseScatterGetWorkspaceSize(src, edge, slot, edges, kmax, out, &size,
                                                                &executor.ptr);
    };
    if (call(tensors.srcT.ptr, tensors.edgeT.ptr, tensors.slotT.ptr, -1, kKmax, tensors.outT.ptr) == ACL_SUCCESS)
    {
        return false;
    }
    TensorHandle badEdge{CreateTensor({kRows - 1}, ACL_INT64, tensors.edge.ptr)};
    TensorHandle badOut{CreateTensor({kEdges, kKmax, kCols + 1}, ACL_FLOAT, tensors.out.ptr)};
    TensorHandle badType{CreateTensor({kRows, kCols}, ACL_INT32, tensors.src.ptr)};
    if (badEdge.ptr == nullptr || badOut.ptr == nullptr || badType.ptr == nullptr ||
        call(tensors.srcT.ptr, badEdge.ptr, tensors.slotT.ptr, kEdges, kKmax, tensors.outT.ptr) == ACL_SUCCESS ||
        call(tensors.srcT.ptr, tensors.edgeT.ptr, tensors.slotT.ptr, kEdges, kKmax, badOut.ptr) == ACL_SUCCESS ||
        call(badType.ptr, tensors.edgeT.ptr, tensors.slotT.ptr, kEdges, kKmax, tensors.outT.ptr) == ACL_SUCCESS)
    {
        return false;
    }

    DeviceBuffer nonContiguous;
    if (!Allocate(nonContiguous, static_cast<size_t>(kRows * kCols * 2) * sizeof(float))) return false;
    const int64_t viewDims[] = {kRows, kCols};
    const int64_t viewStrides[] = {kCols * 2, 1};
    const int64_t storageDims[] = {kRows, kCols * 2};
    TensorHandle strided{
        aclCreateTensor(viewDims, 2, ACL_FLOAT, viewStrides, 0, ACL_FORMAT_ND, storageDims, 2, nonContiguous.ptr)};
    if (strided.ptr == nullptr ||
        call(strided.ptr, tensors.edgeT.ptr, tensors.slotT.ptr, kEdges, kKmax, tensors.outT.ptr) == ACL_SUCCESS)
    {
        return false;
    }
    return aclnnMattergenRaggedDenseScatterGetWorkspaceSize(tensors.srcT.ptr, tensors.edgeT.ptr, tensors.slotT.ptr,
                                                            kEdges, kKmax, tensors.outT.ptr, nullptr,
                                                            &executor.ptr) != ACL_SUCCESS &&
           aclnnMattergenRaggedDenseScatterGetWorkspaceSize(tensors.srcT.ptr, tensors.edgeT.ptr, tensors.slotT.ptr,
                                                            kEdges, kKmax, tensors.outT.ptr, &size,
                                                            nullptr) != ACL_SUCCESS;
}

bool RunNormal(AclContext& context)
{
    NormalTensors tensors;
    if (!InitializeNormal(tensors) || !RejectInvalidMetadata(tensors)) return false;
    uint64_t workspaceSize = 0U;
    ExecutorHandle executor;
    if (aclnnMattergenRaggedDenseScatterGetWorkspaceSize(tensors.srcT.ptr, tensors.edgeT.ptr, tensors.slotT.ptr, kEdges,
                                                         kKmax, tensors.outT.ptr, &workspaceSize,
                                                         &executor.ptr) != ACL_SUCCESS ||
        workspaceSize < static_cast<uint64_t>(kRows) * sizeof(int64_t))
    {
        return false;
    }
    if (aclnnMattergenRaggedDenseScatter(nullptr, workspaceSize, executor.ptr, context.stream) == ACL_SUCCESS ||
        aclnnMattergenRaggedDenseScatter(nullptr, workspaceSize, executor.ptr, nullptr) == ACL_SUCCESS)
    {
        return false;
    }
    DeviceBuffer workspace;
    if (!Allocate(workspace, workspaceSize) ||
        aclnnMattergenRaggedDenseScatter(workspace.ptr, workspaceSize - 1U, executor.ptr, context.stream) ==
            ACL_SUCCESS ||
        aclnnMattergenRaggedDenseScatter(workspace.ptr, workspaceSize, executor.ptr, context.stream) != ACL_SUCCESS ||
        aclrtSynchronizeStream(context.stream) != ACL_SUCCESS)
    {
        return false;
    }
    std::vector<float> actual(tensors.expected.size(), 1.0F);
    const size_t bytes = actual.size() * sizeof(float);
    if (aclrtMemcpy(actual.data(), bytes, tensors.out.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return false;
    }
    std::vector<double> expected(tensors.expected.begin(), tensors.expected.end());
    return Verify("ragged_dense_scatter", actual, expected, 0.0F);
}

bool RunEmptyT(AclContext& context)
{
    constexpr int64_t edges = 3;
    constexpr int64_t kmax = 2;
    constexpr int64_t cols = 5;
    DeviceBuffer dummy;
    DeviceBuffer out;
    DeviceBuffer workspace;
    const size_t outElements = static_cast<size_t>(edges * kmax * cols);
    if (!Allocate(dummy, 64) || !Allocate(out, outElements * sizeof(float))) return false;
    TensorHandle src{CreateTensor({0, cols}, ACL_FLOAT, dummy.ptr)};
    TensorHandle edge{CreateTensor({0}, ACL_INT64, dummy.ptr)};
    TensorHandle slot{CreateTensor({0}, ACL_INT64, dummy.ptr)};
    TensorHandle outT{CreateTensor({edges, kmax, cols}, ACL_FLOAT, out.ptr)};
    if (src.ptr == nullptr || edge.ptr == nullptr || slot.ptr == nullptr || outT.ptr == nullptr) return false;
    uint64_t workspaceSize = 0U;
    ExecutorHandle executor;
    if (aclnnMattergenRaggedDenseScatterGetWorkspaceSize(src.ptr, edge.ptr, slot.ptr, edges, kmax, outT.ptr,
                                                         &workspaceSize, &executor.ptr) != ACL_SUCCESS ||
        !Allocate(workspace, workspaceSize) ||
        aclnnMattergenRaggedDenseScatter(workspace.ptr, workspaceSize, executor.ptr, context.stream) != ACL_SUCCESS ||
        aclrtSynchronizeStream(context.stream) != ACL_SUCCESS)
    {
        return false;
    }
    std::vector<float> actual(outElements, 1.0F);
    const size_t bytes = actual.size() * sizeof(float);
    if (aclrtMemcpy(actual.data(), bytes, out.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) return false;
    return std::all_of(actual.begin(), actual.end(), [](float value) { return value == 0.0F; });
}

bool RunEmptyOutput(AclContext& context)
{
    DeviceBuffer dummy;
    if (!Allocate(dummy, 64)) return false;
    TensorHandle src{CreateTensor({0, 3}, ACL_FLOAT, dummy.ptr)};
    TensorHandle edge{CreateTensor({0}, ACL_INT64, dummy.ptr)};
    TensorHandle slot{CreateTensor({0}, ACL_INT64, dummy.ptr)};
    TensorHandle out{CreateTensor({0, 4, 3}, ACL_FLOAT, dummy.ptr)};
    if (src.ptr == nullptr || edge.ptr == nullptr || slot.ptr == nullptr || out.ptr == nullptr) return false;
    uint64_t workspaceSize = 1U;
    ExecutorHandle executor;
    if (aclnnMattergenRaggedDenseScatterGetWorkspaceSize(src.ptr, edge.ptr, slot.ptr, 0, 4, out.ptr, &workspaceSize,
                                                         &executor.ptr) != ACL_SUCCESS ||
        workspaceSize != 0U)
    {
        return false;
    }
    return aclnnMattergenRaggedDenseScatter(nullptr, 0U, executor.ptr, context.stream) == ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    const int32_t device = argc > 1 ? std::atoi(argv[1]) : 0;
    if (!InitAcl(context, device) || !RunNormal(context) || !RunEmptyT(context) || !RunEmptyOutput(context))
    {
        std::cerr << "MattergenRaggedDenseScatter public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MattergenRaggedDenseScatter public ACLNN smoke PASSED\n";
    return 0;
}
