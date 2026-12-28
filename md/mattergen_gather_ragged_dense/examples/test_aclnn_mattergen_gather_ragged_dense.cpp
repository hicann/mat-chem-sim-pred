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
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "../../common/mattergen_acl_smoke_utils.h"
#include "../tests/cpu_reference.h"
#if __has_include("aclnn_mattergen_gather_ragged_dense.h")
#include "aclnn_mattergen_gather_ragged_dense.h"
#else
#include "op_host/mattergen_gather_ragged_dense_host.h"
#endif

using namespace mattergen_smoke;

namespace
{
struct GatherCaseState
{
    DeviceBuffer srcD, idSrcD, idEdgeD, idSlotD, outD, workspace;
    TensorHandle srcT, idSrcT, idEdgeT, idSlotT, outT;
    ExecutorHandle executor;
    uint64_t workspaceSize = 0U;
    size_t outputBytes = 0U;
};

bool UploadCaseInputs(GatherCaseState& state, const std::vector<float>& src, const std::vector<int64_t>& idSrc,
                      const std::vector<int64_t>& idEdge, const std::vector<int64_t>& idSlot)
{
    return Upload(state.srcD, src, src.empty() ? 1U : src.size()) &&
           Upload(state.idSrcD, idSrc, idSrc.empty() ? 1U : idSrc.size()) &&
           Upload(state.idEdgeD, idEdge, idEdge.empty() ? 1U : idEdge.size()) &&
           Upload(state.idSlotD, idSlot, idSlot.empty() ? 1U : idSlot.size()) &&
           Allocate(state.outD, std::max<size_t>(state.outputBytes, 64U));
}

bool CreateCaseTensors(GatherCaseState& state, size_t idSrcSize, size_t idEdgeSize, size_t idSlotSize, int64_t numEdges,
                       int64_t kmax, int64_t numCols)
{
    state.srcT.ptr = CreateTensor({numEdges, numCols}, ACL_FLOAT, state.srcD.ptr);
    state.idSrcT.ptr = CreateTensor({static_cast<int64_t>(idSrcSize)}, ACL_INT64, state.idSrcD.ptr);
    state.idEdgeT.ptr = CreateTensor({static_cast<int64_t>(idEdgeSize)}, ACL_INT64, state.idEdgeD.ptr);
    state.idSlotT.ptr = CreateTensor({static_cast<int64_t>(idSlotSize)}, ACL_INT64, state.idSlotD.ptr);
    state.outT.ptr = CreateTensor({numEdges, kmax, numCols}, ACL_FLOAT, state.outD.ptr);
    return state.srcT.ptr != nullptr && state.idSrcT.ptr != nullptr && state.idEdgeT.ptr != nullptr &&
           state.idSlotT.ptr != nullptr && state.outT.ptr != nullptr;
}

bool PrepareWorkspace(GatherCaseState& state, int64_t numEdges, int64_t kmax, size_t numRows)
{
    if (aclnnMattergenGatherRaggedDenseGetWorkspaceSize(state.srcT.ptr, state.idSrcT.ptr, state.idEdgeT.ptr,
                                                        state.idSlotT.ptr, numEdges, kmax, state.outT.ptr,
                                                        &state.workspaceSize, &state.executor.ptr) != ACL_SUCCESS ||
        state.executor.ptr == nullptr)
    {
        return false;
    }
    const bool emptyOutput = numEdges == 0 || kmax == 0;
    if ((emptyOutput && state.workspaceSize != 0U) || (!emptyOutput && numRows == 0U && state.workspaceSize != 0U) ||
        (numRows != 0U && state.workspaceSize < numRows * sizeof(int64_t)))
    {
        return false;
    }
    return state.workspaceSize == 0U || Allocate(state.workspace, state.workspaceSize);
}

bool RejectInvalidLaunches(const GatherCaseState& state, aclrtStream stream)
{
    if (state.workspaceSize > 0U)
    {
        if (aclnnMattergenGatherRaggedDense(nullptr, 0U, state.executor.ptr, stream) == ACL_SUCCESS ||
            aclnnMattergenGatherRaggedDense(state.workspace.ptr, state.workspaceSize - 1U, state.executor.ptr,
                                            stream) == ACL_SUCCESS)
        {
            return false;
        }
    }
    return aclnnMattergenGatherRaggedDense(state.workspace.ptr, state.workspaceSize, state.executor.ptr, nullptr) !=
           ACL_SUCCESS;
}

bool ExecuteCase(GatherCaseState& state, aclrtStream stream)
{
    if (state.outputBytes > 0U &&
        aclrtMemset(state.outD.ptr, state.outputBytes, 0x7F, state.outputBytes) != ACL_SUCCESS)
    {
        return false;
    }
    return aclnnMattergenGatherRaggedDense(state.workspace.ptr, state.workspaceSize, state.executor.ptr, stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool VerifyCase(const GatherCaseState& state, const std::string& name, const std::vector<float>& src,
                const std::vector<int64_t>& idSrc, const std::vector<int64_t>& idEdge,
                const std::vector<int64_t>& idSlot, int64_t numEdges, int64_t kmax, int64_t numCols)
{
    std::vector<float> actual(state.outputBytes / sizeof(float), 1.0F);
    if (state.outputBytes > 0U && aclrtMemcpy(actual.data(), state.outputBytes, state.outD.ptr, state.outputBytes,
                                              ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return false;
    }
    const auto expected =
        mattergen_grd_reference::GatherRaggedDense(src, idSrc, idEdge, idSlot, numEdges, kmax, numCols);
    const bool ok = mattergen_grd_reference::BitEqual(actual, expected);
    std::cout << name << " workspace=" << state.workspaceSize << " bytes, bit_exact=" << ok << '\n';
    return ok;
}

bool RunCase(AclContext& context, const std::string& name, const std::vector<float>& src,
             const std::vector<int64_t>& idSrc, const std::vector<int64_t>& idEdge, const std::vector<int64_t>& idSlot,
             int64_t numEdges, int64_t kmax, int64_t numCols)
{
    GatherCaseState state;
    state.outputBytes = static_cast<size_t>(numEdges * kmax * numCols) * sizeof(float);
    if (!UploadCaseInputs(state, src, idSrc, idEdge, idSlot)) return false;
    if (!CreateCaseTensors(state, idSrc.size(), idEdge.size(), idSlot.size(), numEdges, kmax, numCols)) return false;
    if (!PrepareWorkspace(state, numEdges, kmax, idSrc.size())) return false;
    if (!RejectInvalidLaunches(state, context.stream)) return false;
    if (!ExecuteCase(state, context.stream)) return false;
    return VerifyCase(state, name, src, idSrc, idEdge, idSlot, numEdges, kmax, numCols);
}

struct RejectedQueryState
{
    DeviceBuffer dummy;
    TensorHandle src, id, out;
    TensorHandle idBadType, idBadRank, idBadLength, srcBadC, outBadC, srcNonContiguous;
};

bool PrepareRejectedQueryBuffer(RejectedQueryState& state)
{
    const std::vector<float> zeroFloat(64, 0.0F);
    return Allocate(state.dummy, 4096U) &&
           aclrtMemcpy(state.dummy.ptr, zeroFloat.size() * sizeof(float), zeroFloat.data(),
                       zeroFloat.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

bool CreateRejectedQueryBaseTensors(RejectedQueryState& state)
{
    state.src.ptr = CreateTensor({2, 8}, ACL_FLOAT, state.dummy.ptr);
    state.id.ptr = CreateTensor({1}, ACL_INT64, state.dummy.ptr);
    state.out.ptr = CreateTensor({2, 2, 8}, ACL_FLOAT, state.dummy.ptr);
    return state.src.ptr != nullptr && state.id.ptr != nullptr && state.out.ptr != nullptr;
}

bool CreateRejectedQueryInvalidTensors(RejectedQueryState& state)
{
    state.idBadType.ptr = CreateTensor({1}, ACL_INT32, state.dummy.ptr);
    state.idBadRank.ptr = CreateTensor({1, 1}, ACL_INT64, state.dummy.ptr);
    state.idBadLength.ptr = CreateTensor({2}, ACL_INT64, state.dummy.ptr);
    state.srcBadC.ptr = CreateTensor({2, 7}, ACL_FLOAT, state.dummy.ptr);
    state.outBadC.ptr = CreateTensor({2, 2, 7}, ACL_FLOAT, state.dummy.ptr);
    const int64_t viewDims[] = {2, 8};
    const int64_t viewStrides[] = {16, 1};
    const int64_t storageDims[] = {2, 16};
    state.srcNonContiguous.ptr =
        aclCreateTensor(viewDims, 2, ACL_FLOAT, viewStrides, 0, ACL_FORMAT_ND, storageDims, 2, state.dummy.ptr);
    return state.idBadType.ptr != nullptr && state.idBadRank.ptr != nullptr && state.idBadLength.ptr != nullptr &&
           state.srcBadC.ptr != nullptr && state.outBadC.ptr != nullptr && state.srcNonContiguous.ptr != nullptr;
}

bool QueryRejected(const RejectedQueryState& state, const aclTensor* src, const aclTensor* idSrc,
                   const aclTensor* idEdge, const aclTensor* idSlot, int64_t numEdges, int64_t kmax,
                   const aclTensor* out, uint64_t* size, ExecutorHandle& executor)
{
    return aclnnMattergenGatherRaggedDenseGetWorkspaceSize(src, idSrc, idEdge, idSlot, numEdges, kmax, out, size,
                                                           &executor.ptr) != ACL_SUCCESS;
}

bool CheckRejectedQueries(const RejectedQueryState& state)
{
    uint64_t size = 0U;
    ExecutorHandle executor;
    bool ok = true;
    ok &= QueryRejected(state, state.srcBadC.ptr, state.id.ptr, state.id.ptr, state.id.ptr, 2, 2, state.outBadC.ptr,
                        &size, executor);
    ok &= QueryRejected(state, state.src.ptr, state.idBadType.ptr, state.id.ptr, state.id.ptr, 2, 2, state.out.ptr,
                        &size, executor);
    ok &= QueryRejected(state, state.src.ptr, state.idBadRank.ptr, state.id.ptr, state.id.ptr, 2, 2, state.out.ptr,
                        &size, executor);
    ok &= QueryRejected(state, state.src.ptr, state.id.ptr, state.idBadLength.ptr, state.id.ptr, 2, 2, state.out.ptr,
                        &size, executor);
    ok &= QueryRejected(state, state.src.ptr, state.id.ptr, state.id.ptr, state.id.ptr, -1, 2, state.out.ptr, &size,
                        executor);
    ok &= QueryRejected(state, state.src.ptr, state.id.ptr, state.id.ptr, state.id.ptr, 2, -1, state.out.ptr, &size,
                        executor);
    ok &= QueryRejected(state, state.srcNonContiguous.ptr, state.id.ptr, state.id.ptr, state.id.ptr, 2, 2,
                        state.out.ptr, &size, executor);
    ok &= QueryRejected(state, state.src.ptr, state.id.ptr, state.id.ptr, state.id.ptr, 2, 2, state.out.ptr, nullptr,
                        executor);
    return ok;
}

bool TestRejectedQueries()
{
    RejectedQueryState state;
    return PrepareRejectedQueryBuffer(state) && CreateRejectedQueryBaseTensors(state) &&
           CreateRejectedQueryInvalidTensors(state) && CheckRejectedQueries(state);
}

bool RunSparseAndEmptyCases(AclContext& context)
{
    constexpr int64_t e = 3, k = 4, c = 8;
    std::vector<float> src(e * c);
    for (size_t i = 0U; i < src.size(); ++i)
    {
        src[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.25F;
    }
    bool ok = RunCase(context, "sparse", src, {2, 0, 2, 1, 0}, {0, 0, 2, 1, 2}, {0, 2, 3, 1, 0}, e, k, c);
    const std::vector<int64_t> empty;
    ok &= RunCase(context, "empty_T", src, empty, empty, empty, e, k, c);
    ok &= RunCase(context, "empty_E", std::vector<float>{}, empty, empty, empty, 0, k, c);
    ok &= RunCase(context, "empty_K", src, empty, empty, empty, e, 0, c);
    return ok;
}

bool RunFullDensityCase(AclContext& context)
{
    constexpr int64_t e = 4, k = 3, c = 64;
    std::vector<float> src(e * c);
    std::vector<int64_t> idSrc(e * k), idEdge(e * k), idSlot(e * k);
    for (size_t i = 0U; i < src.size(); ++i)
    {
        src[i] = static_cast<float>(i + 1U);
    }
    for (int64_t row = 0; row < e * k; ++row)
    {
        idSrc[row] = (row * 3) % e;
        idEdge[row] = row / k;
        idSlot[row] = row % k;
    }
    return RunCase(context, "full_density", src, idSrc, idEdge, idSlot, e, k, c);
}

bool RunUbRowBoundaryCase(AclContext& context)
{
    std::vector<float> src(4096);
    for (size_t i = 0U; i < src.size(); ++i)
    {
        src[i] = static_cast<float>(i) * 0.001F;
    }
    return RunCase(context, "UB_row_boundary", src, {0}, {0}, {0}, 1, 1, 4096);
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0))
    {
        return 1;
    }
    bool ok = RunSparseAndEmptyCases(context);
    ok &= RunFullDensityCase(context);
    ok &= RunUbRowBoundaryCase(context);
    ok &= TestRejectedQueries();
    if (!ok)
    {
        std::cerr << "MattergenGatherRaggedDense public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MattergenGatherRaggedDense public ACLNN smoke PASSED\n";
    return 0;
}
