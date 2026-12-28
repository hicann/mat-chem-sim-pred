/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "../../common/mattergen_acl_smoke_utils.h"
#if __has_include("aclnn_mattergen_reorder_symmetric_edges.h")
#include "aclnn_mattergen_reorder_symmetric_edges.h"
#else
#include "op_host/mattergen_reorder_symmetric_edges_host.h"
#endif
using namespace mattergen_smoke;
namespace
{
template <typename T>
bool Bits(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

struct ReorderInput
{
    const std::vector<int64_t> edge = {0, 1, 2, 2, 3, 1, 1, 0, 2, 2, 1, 3};
    const std::vector<int64_t> nb = {4, 2};
    const std::vector<float> cell = {1, 2, 3, 4, 5, 6, -1, 0, 2, 1, 0, 0, 7, 8, 9, 0, 0, -2};
    const std::vector<float> dist = {.25, .5, .75, 1, 1.25, 1.5};
    std::vector<float> vector = std::vector<float>(18);

    ReorderInput()
    {
        for (size_t i = 0; i < vector.size(); ++i) vector[i] = i + .125F;
    }
};

struct ReorderCaseState
{
    DeviceBuffer edgeD, cellD, nbD, distD, vectorD;
    DeviceBuffer edgeO, cellO, nbO, distO, vectorO, countO, workspace;
    TensorHandle edgeT, cellT, nbT, distT, vectorT;
    TensorHandle edgeOT, cellOT, nbOT, distOT, vectorOT, countOT;
    ExecutorHandle executor;
    uint64_t ws = 0U;
};

struct ReorderHostOutput
{
    std::vector<int64_t> edge, nb, count;
    std::vector<float> cell, dist, vector;
};

bool UploadInputs(ReorderCaseState& state, const ReorderInput& input)
{
    return Upload(state.edgeD, input.edge, input.edge.size()) && Upload(state.cellD, input.cell, input.cell.size()) &&
           Upload(state.nbD, input.nb, input.nb.size()) && Upload(state.distD, input.dist, input.dist.size()) &&
           Upload(state.vectorD, input.vector, input.vector.size());
}

bool InitializeOutputs(ReorderCaseState& state, int64_t cap)
{
    return Upload(state.edgeO, std::vector<int64_t>(2 * cap, 991), 2 * cap) &&
           Upload(state.cellO, std::vector<float>(3 * cap, 77), 3 * cap) && Allocate(state.nbO, 2 * sizeof(int64_t)) &&
           Upload(state.distO, std::vector<float>(cap, 77), cap) &&
           Upload(state.vectorO, std::vector<float>(3 * cap, 77), 3 * cap) && Allocate(state.countO, sizeof(int64_t));
}

void CreateCaseTensors(ReorderCaseState& state, int64_t cap)
{
    state.edgeT.ptr = CreateTensor({2, 6}, ACL_INT64, state.edgeD.ptr);
    state.cellT.ptr = CreateTensor({6, 3}, ACL_FLOAT, state.cellD.ptr);
    state.nbT.ptr = CreateTensor({2}, ACL_INT64, state.nbD.ptr);
    state.distT.ptr = CreateTensor({6}, ACL_FLOAT, state.distD.ptr);
    state.vectorT.ptr = CreateTensor({6, 3}, ACL_FLOAT, state.vectorD.ptr);
    state.edgeOT.ptr = CreateTensor({2, cap}, ACL_INT64, state.edgeO.ptr);
    state.cellOT.ptr = CreateTensor({cap, 3}, ACL_FLOAT, state.cellO.ptr);
    state.nbOT.ptr = CreateTensor({2}, ACL_INT64, state.nbO.ptr);
    state.distOT.ptr = CreateTensor({cap}, ACL_FLOAT, state.distO.ptr);
    state.vectorOT.ptr = CreateTensor({cap, 3}, ACL_FLOAT, state.vectorO.ptr);
    state.countOT.ptr = CreateTensor({1}, ACL_INT64, state.countO.ptr);
}

bool NullQueryRejected(const ReorderCaseState& state, const aclTensor* edge, const aclTensor* cellOut, int64_t cap)
{
    uint64_t nullWs = 0U;
    ExecutorHandle nullExecutor;
    const aclError status = aclnnMattergenReorderSymmetricEdgesGetWorkspaceSize(
        edge, state.cellT.ptr, state.nbT.ptr, state.distT.ptr, state.vectorT.ptr, cap, state.edgeOT.ptr, cellOut,
        state.nbOT.ptr, state.distOT.ptr, state.vectorOT.ptr, state.countOT.ptr, &nullWs, &nullExecutor.ptr);
    return status != ACL_SUCCESS && nullExecutor.ptr == nullptr && nullWs == 0U;
}

bool RejectNullTensorQueries(const ReorderCaseState& state, int64_t cap)
{
    TensorHandle nullEdgeT{CreateTensor({2, 6}, ACL_INT64, nullptr)};
    TensorHandle nullCellOT{CreateTensor({cap, 3}, ACL_FLOAT, nullptr)};
    if (nullEdgeT.ptr == nullptr || nullCellOT.ptr == nullptr) return false;
    return NullQueryRejected(state, nullEdgeT.ptr, state.cellOT.ptr, cap) &&
           NullQueryRejected(state, state.edgeT.ptr, nullCellOT.ptr, cap);
}

bool PrepareWorkspace(ReorderCaseState& state, int64_t cap)
{
    if (aclnnMattergenReorderSymmetricEdgesGetWorkspaceSize(
            state.edgeT.ptr, state.cellT.ptr, state.nbT.ptr, state.distT.ptr, state.vectorT.ptr, cap, state.edgeOT.ptr,
            state.cellOT.ptr, state.nbOT.ptr, state.distOT.ptr, state.vectorOT.ptr, state.countOT.ptr, &state.ws,
            &state.executor.ptr) != ACL_SUCCESS)
    {
        return false;
    }
    return Allocate(state.workspace, state.ws);
}

bool Execute(ReorderCaseState& state, aclrtStream stream)
{
    return aclnnMattergenReorderSymmetricEdges(state.workspace.ptr, state.ws, state.executor.ptr, stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool DownloadOutputs(const ReorderCaseState& state, int64_t cap, ReorderHostOutput& out)
{
    out.edge.resize(2 * cap);
    out.nb.resize(2);
    out.count.resize(1);
    out.cell.resize(3 * cap);
    out.dist.resize(cap);
    out.vector.resize(3 * cap);
    return Download(out.edge, state.edgeO) && Download(out.cell, state.cellO) && Download(out.nb, state.nbO) &&
           Download(out.dist, state.distO) && Download(out.vector, state.vectorO) &&
           Download(out.count, state.countO) && out.count[0] == 6;
}

bool VerifyCapacityFailure(const ReorderHostOutput& out)
{
    return out.edge == std::vector<int64_t>(10, 991) && out.cell == std::vector<float>(15, 77) &&
           out.dist == std::vector<float>(5, 77) && out.vector == std::vector<float>(15, 77);
}

bool VerifyEdgesAndDistances(const ReorderHostOutput& out, int64_t cap)
{
    if (cap != 8 || out.nb != std::vector<int64_t>({4, 2})) return false;
    const std::vector<int64_t> expectedEdge = {0, 2, 1, 2, 1, 3, 1, 2, 0, 2, 3, 1};
    for (size_t i = 0; i < 6; ++i)
    {
        if (out.edge[i] != expectedEdge[i] || out.edge[cap + i] != expectedEdge[6 + i]) return false;
    }
    return out.dist[0] == .25F && out.dist[1] == .75F && out.dist[2] == .25F && out.dist[3] == .75F &&
           out.dist[4] == 1.5F && out.dist[5] == 1.5F;
}

bool VerifyCellsAndVectors(const ReorderHostOutput& out)
{
    const std::vector<float> expectedCell = {1, 2, 3, -1, 0, 2, -1, -2, -3, 1, -0.0F, -2, 0, 0, -2, -0.0F, -0.0F, 2};
    const std::vector<float> expectedVector = {.125F,   1.125F,  2.125F,  6.125F,   7.125F,   8.125F,
                                               -.125F,  -1.125F, -2.125F, -6.125F,  -7.125F,  -8.125F,
                                               15.125F, 16.125F, 17.125F, -15.125F, -16.125F, -17.125F};
    const std::vector<float> gotCellValid(out.cell.begin(), out.cell.begin() + 18);
    const std::vector<float> gotVectorValid(out.vector.begin(), out.vector.begin() + 18);
    return Bits(gotCellValid, expectedCell) && Bits(gotVectorValid, expectedVector);
}

bool VerifyReexecution(ReorderCaseState& state, aclrtStream stream)
{
    // Re-query/re-execution uses the same executor, layout and stream.
    if (aclnnMattergenReorderSymmetricEdges(state.workspace.ptr, state.ws - 1, state.executor.ptr, stream) ==
            ACL_SUCCESS ||
        aclnnMattergenReorderSymmetricEdges(nullptr, state.ws, state.executor.ptr, stream) == ACL_SUCCESS)
    {
        return false;
    }
    return Execute(state, stream);
}

bool Run(AclContext& context, int64_t cap)
{
    const ReorderInput input;
    ReorderCaseState state;
    if (!UploadInputs(state, input) || !InitializeOutputs(state, cap)) return false;
    CreateCaseTensors(state, cap);
    if (cap == 8 && !RejectNullTensorQueries(state, cap)) return false;
    if (!PrepareWorkspace(state, cap) || !Execute(state, context.stream)) return false;
    ReorderHostOutput out;
    if (!DownloadOutputs(state, cap, out)) return false;
    if (cap == 5) return VerifyCapacityFailure(out);
    if (!VerifyEdgesAndDistances(out, cap) || !VerifyCellsAndVectors(out)) return false;
    return VerifyReexecution(state, context.stream);
}
}  // namespace
int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context, 8) || !Run(context, 5))
    {
        std::cerr << "MattergenReorderSymmetricEdges ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MattergenReorderSymmetricEdges ACLNN smoke PASSED\n";
    return 0;
}
