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
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../../common/acl_smoke_utils.h"
#include "acl/acl.h"
#if __has_include("aclnn_mace_scatter_mul_add.h")
#include "aclnn_mace_scatter_mul_add.h"
#else
#include "op_host/mace_scatter_mul_add_host.h"
#endif

using namespace mace_off_smoke;
namespace
{
constexpr int64_t kNodes = 2;
constexpr int64_t kEdges = 3;
constexpr int64_t kNumU = 96;
constexpr int64_t kNumL = 16;
constexpr int64_t kWeightStride = 384;
constexpr int64_t kOutDim = 1536;
constexpr int64_t kBlockDims[4] = {1, 3, 5, 7};
constexpr int64_t kBlockOffsets[4] = {0, 96, 384, 864};
constexpr int64_t kYBlockOffsets[4] = {0, 1, 4, 9};

struct TestCase
{
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> w;
    std::vector<int32_t> offsets;
    std::vector<int32_t> csrE;
    std::vector<int32_t> csrSnd;
    std::vector<int32_t> perm;
};

struct DeviceState
{
    DeviceBuffer xD, yD, wD, offsetsD, csrED, csrSndD, permD, outD, workspace;
    TensorHandle xT, yT, wT, offsetsT, csrET, csrSndT, permT, outT;
    ExecutorHandle executor;
    uint64_t workspaceSize = 0;
};

std::vector<int32_t> BuildPermutation()
{
    std::vector<int32_t> perm(kOutDim, 0);
    for (int64_t b = 0; b < 4; ++b)
    {
        for (int64_t u = 0; u < kNumU; ++u)
        {
            for (int64_t m = 0; m < kBlockDims[b]; ++m)
            {
                const int64_t i = kBlockOffsets[b] + u * kBlockDims[b] + m;
                perm[static_cast<size_t>(i)] =
                    static_cast<int32_t>(((kYBlockOffsets[b] + m) * kNumU + u) * static_cast<int64_t>(sizeof(float)));
            }
        }
    }
    return perm;
}

TestCase BuildTestCase()
{
    TestCase test;
    test.x.resize(kNodes * kNumU);
    test.y.resize(kEdges * kNumL);
    test.w.resize(kEdges * kWeightStride);
    for (size_t i = 0; i < test.x.size(); ++i)
    {
        test.x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.01F;
    }
    for (size_t i = 0; i < test.y.size(); ++i)
    {
        test.y[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.02F;
    }
    for (size_t i = 0; i < test.w.size(); ++i)
    {
        test.w[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.01F;
    }
    test.offsets = {0, 1, 3};
    test.csrE = {2, 0, 1};
    test.csrSnd = {0, 0, 1};
    test.perm = BuildPermutation();
    return test;
}

void AccumulateBlock(std::vector<double>& acc, const TestCase& test, int64_t dst, int64_t edge, int64_t sender,
                     int64_t block)
{
    const int64_t dim = kBlockDims[block];
    for (int64_t u = 0; u < kNumU; ++u)
    {
        for (int64_t m = 0; m < dim; ++m)
        {
            const int64_t outIndex = kBlockOffsets[block] + u * dim + m;
            acc[static_cast<size_t>(dst * kOutDim + outIndex)] +=
                static_cast<double>(test.x[static_cast<size_t>(sender * kNumU + u)]) *
                static_cast<double>(test.w[static_cast<size_t>(edge * kWeightStride + 96 * block + u)]) *
                static_cast<double>(test.y[static_cast<size_t>(edge * kNumL + kYBlockOffsets[block] + m)]);
        }
    }
}

void AccumulateEdge(std::vector<double>& acc, const TestCase& test, int64_t dst, int32_t slot)
{
    const int64_t edge = test.csrE[slot];
    const int64_t sender = test.csrSnd[slot];
    for (int64_t block = 0; block < 4; ++block)
    {
        AccumulateBlock(acc, test, dst, edge, sender, block);
    }
}

std::vector<double> ComputeReference(const TestCase& test)
{
    std::vector<double> acc(static_cast<size_t>(kNodes * kOutDim), 0.0);
    for (int64_t dst = 0; dst < kNodes; ++dst)
    {
        for (int32_t slot = test.offsets[dst]; slot < test.offsets[dst + 1]; ++slot)
        {
            AccumulateEdge(acc, test, dst, slot);
        }
    }
    return acc;
}

bool PrepareDeviceCase(const TestCase& test, DeviceState& state)
{
    if (!Upload(state.xD, test.x, test.x.size()) || !Upload(state.yD, test.y, test.y.size()) ||
        !Upload(state.wD, test.w, test.w.size()) || !Upload(state.offsetsD, test.offsets, 16) ||
        !Upload(state.csrED, test.csrE, 8) || !Upload(state.csrSndD, test.csrSnd, 8) ||
        !Upload(state.permD, test.perm, test.perm.size()) ||
        !Allocate(state.outD, static_cast<size_t>(kNodes * kOutDim) * sizeof(float)))
    {
        return false;
    }
    state.xT.ptr = CreateTensor({kNodes, kNumU}, ACL_FLOAT, state.xD.ptr);
    state.yT.ptr = CreateTensor({kEdges, kNumL}, ACL_FLOAT, state.yD.ptr);
    state.wT.ptr = CreateTensor({kEdges, kWeightStride}, ACL_FLOAT, state.wD.ptr);
    state.offsetsT.ptr = CreateTensor({kNodes + 1}, ACL_INT32, state.offsetsD.ptr);
    state.csrET.ptr = CreateTensor({kEdges}, ACL_INT32, state.csrED.ptr);
    state.csrSndT.ptr = CreateTensor({kEdges}, ACL_INT32, state.csrSndD.ptr);
    state.permT.ptr = CreateTensor({kOutDim}, ACL_INT32, state.permD.ptr);
    state.outT.ptr = CreateTensor({kNodes, kOutDim}, ACL_FLOAT, state.outD.ptr);
    return state.xT.ptr != nullptr && state.yT.ptr != nullptr && state.wT.ptr != nullptr &&
           state.offsetsT.ptr != nullptr && state.csrET.ptr != nullptr && state.csrSndT.ptr != nullptr &&
           state.permT.ptr != nullptr && state.outT.ptr != nullptr;
}

bool ExecuteValidCase(AclContext& context, DeviceState& state)
{
    if (aclnnMaceScatterMulAddGetWorkspaceSize(state.xT.ptr, state.yT.ptr, state.wT.ptr, state.offsetsT.ptr,
                                               state.csrET.ptr, state.csrSndT.ptr, state.permT.ptr, state.outT.ptr,
                                               &state.workspaceSize, &state.executor.ptr) != ACL_SUCCESS)
    {
        return false;
    }
    return Allocate(state.workspace, static_cast<size_t>(state.workspaceSize)) &&
           aclnnMaceScatterMulAdd(state.workspace.ptr, state.workspaceSize, state.executor.ptr, context.stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

bool VerifyOutput(const TestCase& test, DeviceState& state)
{
    std::vector<float> actual(static_cast<size_t>(kNodes * kOutDim), 0.0F);
    const size_t outBytes = actual.size() * sizeof(float);
    if (aclrtMemcpy(actual.data(), outBytes, state.outD.ptr, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return false;
    }
    const std::vector<double> expected = ComputeReference(test);
    return Verify("MaceScatterMulAdd", actual, expected);
}

bool CheckNegativeCases(DeviceState& state)
{
    TensorHandle badPerm{CreateTensor({1}, ACL_INT32, state.permD.ptr)};
    uint64_t badWorkspaceSize = 0;
    ExecutorHandle badExecutor;
    const auto badStatus = aclnnMaceScatterMulAddGetWorkspaceSize(
        state.xT.ptr, state.yT.ptr, state.wT.ptr, state.offsetsT.ptr, state.csrET.ptr, state.csrSndT.ptr, badPerm.ptr,
        state.outT.ptr, &badWorkspaceSize, &badExecutor.ptr);
    if (badStatus == ACL_SUCCESS)
    {
        std::cerr << "Invalid perm shape was not rejected\n";
        return false;
    }
    std::cout << "invalid_perm_status=" << badStatus << " (expected rejection)\n";
    return true;
}

bool RunSmoke(AclContext& context)
{
    const TestCase test = BuildTestCase();
    DeviceState state;
    if (!PrepareDeviceCase(test, state))
    {
        std::cerr << "Device preparation failed\n";
        return false;
    }
    if (!ExecuteValidCase(context, state))
    {
        std::cerr << "ACLNN execution failed\n";
        return false;
    }
    if (!VerifyOutput(test, state))
    {
        std::cerr << "Output verification failed\n";
        return false;
    }
    return CheckNegativeCases(state);
}
}  // namespace

int main(int argc, char** argv)
{
    const int32_t device = argc > 1 ? std::atoi(argv[1]) : 0;
    AclContext context;
    if (!InitAcl(context, device))
    {
        return 1;
    }
    if (!RunSmoke(context))
    {
        std::cerr << "MaceScatterMulAdd ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MaceScatterMulAdd ACLNN smoke PASSED\n";
    return 0;
}
