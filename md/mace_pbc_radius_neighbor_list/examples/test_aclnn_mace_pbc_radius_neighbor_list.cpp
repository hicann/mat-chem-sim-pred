/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <iostream>
#include <vector>

#include "../../common/acl_smoke_utils.h"
#if __has_include("aclnn_mace_pbc_radius_neighbor_list.h")
#include "aclnn_mace_pbc_radius_neighbor_list.h"
#else
#include "op_host/mace_pbc_radius_neighbor_list_host.h"
#endif

using namespace mace_off_smoke;
namespace
{
struct ReferenceResult
{
    std::vector<int32_t> edgeIndex;
    std::vector<int32_t> unitShifts;
    std::vector<int32_t> perGraph;
    int32_t total = 0;
};

struct TestCase
{
    std::vector<float> positions;
    std::vector<int32_t> ptr;
    std::vector<float> cell;
    std::vector<int32_t> shifts;
    double cutoff = 1.25;
    int64_t maxGraphN = 2;
    int64_t eMax = 0;
    ReferenceResult expected;
};

struct DeviceState
{
    DeviceBuffer posD, ptrD, cellD, shiftsD, edgeD, unitD, numPgD, numTotD, workspace;
    TensorHandle posT{nullptr}, ptrT{nullptr}, cellT{nullptr}, shiftsT{nullptr};
    TensorHandle edgeT{nullptr}, unitT{nullptr}, numPgT{nullptr}, numTotT{nullptr};
    ExecutorHandle executor;
    uint64_t wsSize = 0;
};

template <typename T>
bool Download(std::vector<T>& values, const DeviceBuffer& source)
{
    return aclrtMemcpy(values.data(), values.size() * sizeof(T), source.ptr, values.size() * sizeof(T),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

float ReferenceDistanceSq(const TestCase& test, int32_t sender, int32_t receiver, int64_t sid, size_t graph)
{
    float distanceSq = 0.0F;
    for (int64_t axis = 0; axis < 3; ++axis)
    {
        float delta = test.positions[receiver * 3 + axis] - test.positions[sender * 3 + axis];
        for (int64_t component = 0; component < 3; ++component)
        {
            delta += static_cast<float>(test.shifts[sid * 3 + component]) * test.cell[graph * 9 + component * 3 + axis];
        }
        distanceSq += delta * delta;
    }
    return distanceSq;
}

bool AppendReferenceEdge(ReferenceResult& result, const TestCase& test, int32_t sender, int32_t receiver, int64_t sid,
                         size_t graph)
{
    const int64_t edge = result.total;
    if (edge >= test.eMax) return false;
    result.edgeIndex[edge] = sender;
    result.edgeIndex[test.eMax + edge] = receiver;
    for (int64_t axis = 0; axis < 3; ++axis)
    {
        result.unitShifts[axis * test.eMax + edge] = test.shifts[sid * 3 + axis];
    }
    ++result.total;
    ++result.perGraph[graph];
    return true;
}

bool AppendGraphReference(const TestCase& test, size_t graph, ReferenceResult& result)
{
    const int64_t shiftCount = static_cast<int64_t>(test.shifts.size() / 3);
    const float cutoffSq = static_cast<float>(test.cutoff * test.cutoff);
    for (int32_t sender = test.ptr[graph]; sender < test.ptr[graph + 1]; ++sender)
    {
        for (int64_t sid = 0; sid < shiftCount; ++sid)
        {
            const bool zeroShift =
                test.shifts[sid * 3] == 0 && test.shifts[sid * 3 + 1] == 0 && test.shifts[sid * 3 + 2] == 0;
            for (int32_t receiver = test.ptr[graph]; receiver < test.ptr[graph + 1]; ++receiver)
            {
                if (sender == receiver && zeroShift) continue;
                if (!(ReferenceDistanceSq(test, sender, receiver, sid, graph) < cutoffSq)) continue;
                if (!AppendReferenceEdge(result, test, sender, receiver, sid, graph)) return false;
            }
        }
    }
    return true;
}

ReferenceResult CpuReference(const TestCase& test)
{
    ReferenceResult result;
    result.edgeIndex.assign(static_cast<size_t>(2 * test.eMax), 0);
    result.unitShifts.assign(static_cast<size_t>(3 * test.eMax), 0);
    result.perGraph.assign(test.ptr.size() - 1, 0);
    for (size_t graph = 0; graph + 1 < test.ptr.size(); ++graph)
    {
        if (!AppendGraphReference(test, graph, result)) return {};
    }
    return result;
}

bool BuildTestCase(TestCase& test)
{
    test.positions = {0.25F, 0.25F, 0.25F, 1.75F, 0.25F, 0.25F, 0.50F, 0.50F, 0.50F};
    test.ptr = {0, 2, 3};
    test.cell = {2.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F, 2.0F,
                 1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    test.shifts = {-1, 0, 0, 0, 0, 0, 1, 0, 0};
    constexpr int64_t shiftCount = 3;
    for (size_t graph = 0; graph + 1 < test.ptr.size(); ++graph)
    {
        const int64_t n = test.ptr[graph + 1] - test.ptr[graph];
        test.eMax += n * (n - 1) * shiftCount + n * (shiftCount - 1);
    }
    test.expected = CpuReference(test);
    return test.expected.total == 4 && test.expected.perGraph == std::vector<int32_t>({2, 2});
}

bool PrepareDeviceCase(const TestCase& test, DeviceState& state)
{
    if (!Upload(state.posD, test.positions, test.positions.size()) || !Upload(state.ptrD, test.ptr, test.ptr.size()) ||
        !Upload(state.cellD, test.cell, test.cell.size()) || !Upload(state.shiftsD, test.shifts, test.shifts.size()) ||
        !Allocate(state.edgeD, static_cast<size_t>(2 * test.eMax) * sizeof(int32_t)) ||
        !Allocate(state.unitD, static_cast<size_t>(3 * test.eMax) * sizeof(int32_t)) ||
        !Allocate(state.numPgD, test.expected.perGraph.size() * sizeof(int32_t)) ||
        !Allocate(state.numTotD, sizeof(int32_t)))
        return false;
    state.posT = TensorHandle{CreateTensor({3, 3}, ACL_FLOAT, state.posD.ptr)};
    state.ptrT = TensorHandle{CreateTensor({3}, ACL_INT32, state.ptrD.ptr)};
    state.cellT = TensorHandle{CreateTensor({2, 3, 3}, ACL_FLOAT, state.cellD.ptr)};
    state.shiftsT = TensorHandle{CreateTensor({3, 3}, ACL_INT32, state.shiftsD.ptr)};
    state.edgeT = TensorHandle{CreateTensor({2, test.eMax}, ACL_INT32, state.edgeD.ptr)};
    state.unitT = TensorHandle{CreateTensor({3, test.eMax}, ACL_INT32, state.unitD.ptr)};
    state.numPgT = TensorHandle{CreateTensor({2}, ACL_INT32, state.numPgD.ptr)};
    state.numTotT = TensorHandle{CreateTensor({1}, ACL_INT32, state.numTotD.ptr)};
    return state.posT.ptr && state.ptrT.ptr && state.cellT.ptr && state.shiftsT.ptr && state.edgeT.ptr &&
           state.unitT.ptr && state.numPgT.ptr && state.numTotT.ptr;
}

bool ExecuteValidCase(AclContext& context, const TestCase& test, DeviceState& state)
{
    if (aclnnMacePbcRadiusNeighborListGetWorkspaceSize(
            state.posT.ptr, state.ptrT.ptr, state.cellT.ptr, state.shiftsT.ptr, test.cutoff, test.eMax, test.maxGraphN,
            state.edgeT.ptr, state.unitT.ptr, state.numPgT.ptr, state.numTotT.ptr, &state.wsSize,
            &state.executor.ptr) != ACL_SUCCESS)
        return false;
    return Allocate(state.workspace, state.wsSize) &&
           aclnnMacePbcRadiusNeighborList(state.workspace.ptr, state.wsSize, state.executor.ptr, context.stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

bool VerifyOutputs(const TestCase& test, DeviceState& state)
{
    std::vector<int32_t> edges(static_cast<size_t>(2 * test.eMax));
    std::vector<int32_t> units(static_cast<size_t>(3 * test.eMax));
    std::vector<int32_t> numPg(test.expected.perGraph.size()), numTot(1);
    if (!Download(edges, state.edgeD) || !Download(units, state.unitD) || !Download(numPg, state.numPgD) ||
        !Download(numTot, state.numTotD) || numTot[0] != test.expected.total || numPg != test.expected.perGraph)
        return false;
    for (int32_t edge = 0; edge < test.expected.total; ++edge)
    {
        if (edges[edge] != test.expected.edgeIndex[edge] ||
            edges[test.eMax + edge] != test.expected.edgeIndex[test.eMax + edge])
            return false;
        for (int64_t axis = 0; axis < 3; ++axis)
        {
            if (units[axis * test.eMax + edge] != test.expected.unitShifts[axis * test.eMax + edge]) return false;
        }
    }
    return true;
}

bool CheckNegativeCases(AclContext& context, const TestCase& test, DeviceState& state)
{
    TensorHandle badEdgeT{CreateTensor({2, test.eMax + 1}, ACL_INT32, state.edgeD.ptr)};
    ExecutorHandle badExecutor;
    uint64_t badWsSize = 0;
    if (!badEdgeT.ptr || aclnnMacePbcRadiusNeighborListGetWorkspaceSize(
                             state.posT.ptr, state.ptrT.ptr, state.cellT.ptr, state.shiftsT.ptr, test.cutoff, test.eMax,
                             test.maxGraphN, badEdgeT.ptr, state.unitT.ptr, state.numPgT.ptr, state.numTotT.ptr,
                             &badWsSize, &badExecutor.ptr) == ACL_SUCCESS)
        return false;
    if (aclnnMacePbcRadiusNeighborList(state.workspace.ptr, state.wsSize - 1, state.executor.ptr, context.stream) ==
        ACL_SUCCESS)
        return false;
    return aclnnMacePbcRadiusNeighborList(nullptr, state.wsSize, state.executor.ptr, context.stream) != ACL_SUCCESS;
}

bool Run(AclContext& context)
{
    TestCase test;
    DeviceState state;
    return BuildTestCase(test) && PrepareDeviceCase(test, state) && ExecuteValidCase(context, test, state) &&
           VerifyOutputs(test, state) && CheckNegativeCases(context, test, state);
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context))
    {
        std::cerr << "MacePbcRadiusNeighborList public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MacePbcRadiusNeighborList public ACLNN smoke PASSED\n";
    return 0;
}
