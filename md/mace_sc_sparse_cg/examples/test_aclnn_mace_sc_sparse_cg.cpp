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
#include <iostream>
#include <vector>

#include "../../common/acl_smoke_utils.h"
#if __has_include("aclnn_mace_sc_sparse_cg.h")
#include "aclnn_mace_sc_sparse_cg.h"
#else
#include "op_host/mace_sc_sparse_cg_host.h"
#endif

using namespace mace_off_smoke;
namespace
{
constexpr int64_t N = 513;  // One full 512-node chunk and a one-node tail chunk.
constexpr int64_t C = 96;
constexpr int64_t D = 16;
constexpr int64_t K1 = 23;
constexpr int64_t K2 = 4;
constexpr int64_t M = N * C;

float Value(int64_t index, int64_t modulus, float scale)
{
    // CWE-369 fix: keep this helper defined for an invalid zero modulus.
    if (modulus == 0) return 0.0F;
    return static_cast<float>(static_cast<int>(index % modulus) - static_cast<int>(modulus / 2)) * scale;
}

struct HostData
{
    std::vector<float> x = std::vector<float>(N * C * D);
    std::vector<float> xt = std::vector<float>(N * D * C);
    std::vector<float> xtm = std::vector<float>(D * M);
    std::vector<float> z1 = std::vector<float>(N * K1 * C);
    std::vector<float> z2 = std::vector<float>(N * K2 * C);
    std::vector<float> z3 = std::vector<float>(N * C);
    std::vector<float> u1 = std::vector<float>(D);
    const std::vector<int32_t> tabJ = {0, 23, 167, 368, 371};
    const std::vector<int32_t> tabV = {0, 1, 3, 5, 7};
    const std::vector<int32_t> tabW = {0, 2, 4, 6, 8};
    const std::vector<float> tabVal = {0.5F, 0.75F, -0.3F, 1.1F, -0.8F};
};

void FillHostNode(HostData& data, int64_t n)
{
    for (int64_t c = 0; c < C; ++c)
    {
        for (int64_t v = 0; v < D; ++v)
        {
            const float value = Value(n * 3 + c * 5 + v * 7, 29, 0.0015F);
            data.x[(n * C + c) * D + v] = value;
            data.xt[(n * D + v) * C + c] = value;
            data.xtm[v * M + n * C + c] = value;
        }
        data.z3[n * C + c] = Value(n * 11 + c, 17, 0.002F);
    }
    for (int64_t k = 0; k < K1; ++k)
    {
        for (int64_t c = 0; c < C; ++c)
        {
            data.z1[(n * K1 + k) * C + c] = Value(n + k * 3 + c * 7, 23, 0.001F);
        }
    }
    for (int64_t k = 0; k < K2; ++k)
    {
        for (int64_t c = 0; c < C; ++c)
        {
            data.z2[(n * K2 + k) * C + c] = Value(n * 2 + k * 5 + c, 19, 0.0012F);
        }
    }
}

HostData MakeHostData()
{
    HostData data;
    for (int64_t n = 0; n < N; ++n)
    {
        FillHostNode(data, n);
    }
    for (int64_t v = 0; v < D; ++v)
    {
        data.u1[v] = Value(v * 3 + 2, 13, 0.003F);
    }
    return data;
}

struct DeviceCase
{
    // Buffers precede handles so tensors and executors are destroyed first.
    DeviceBuffer xD, xtD, xtmD, z1D, z2D, z3D, u1D;
    DeviceBuffer tjD, tvD, twD, valD, outD, workspace;
    TensorHandle xT, xtT, xtmT, z1T, z2T, z3T, u1T;
    TensorHandle tjT, tvT, twT, valT, outT;
    ExecutorHandle executor;
    uint64_t wsSize = 0;
};

bool UploadInputs(const HostData& host, DeviceCase& device)
{
    return Upload(device.xD, host.x, host.x.size()) && Upload(device.xtD, host.xt, host.xt.size()) &&
           Upload(device.xtmD, host.xtm, host.xtm.size()) && Upload(device.z1D, host.z1, host.z1.size()) &&
           Upload(device.z2D, host.z2, host.z2.size()) && Upload(device.z3D, host.z3, host.z3.size()) &&
           Upload(device.u1D, host.u1, host.u1.size()) && Upload(device.tjD, host.tabJ, host.tabJ.size()) &&
           Upload(device.tvD, host.tabV, host.tabV.size()) && Upload(device.twD, host.tabW, host.tabW.size()) &&
           Upload(device.valD, host.tabVal, host.tabVal.size()) &&
           Allocate(device.outD, host.z3.size() * sizeof(float));
}

bool CreateTensors(DeviceCase& device)
{
    device.xT.ptr = CreateTensor({N, C, D}, ACL_FLOAT, device.xD.ptr);
    device.xtT.ptr = CreateTensor({N, D, C}, ACL_FLOAT, device.xtD.ptr);
    device.xtmT.ptr = CreateTensor({D, M}, ACL_FLOAT, device.xtmD.ptr);
    device.z1T.ptr = CreateTensor({N, K1, C}, ACL_FLOAT, device.z1D.ptr);
    device.z2T.ptr = CreateTensor({N, K2, C}, ACL_FLOAT, device.z2D.ptr);
    device.z3T.ptr = CreateTensor({N, C}, ACL_FLOAT, device.z3D.ptr);
    device.u1T.ptr = CreateTensor({D}, ACL_FLOAT, device.u1D.ptr);
    device.tjT.ptr = CreateTensor({5}, ACL_INT32, device.tjD.ptr);
    device.tvT.ptr = CreateTensor({5}, ACL_INT32, device.tvD.ptr);
    device.twT.ptr = CreateTensor({5}, ACL_INT32, device.twD.ptr);
    device.valT.ptr = CreateTensor({5}, ACL_FLOAT, device.valD.ptr);
    device.outT.ptr = CreateTensor({N, C}, ACL_FLOAT, device.outD.ptr);
    return device.xT.ptr && device.xtT.ptr && device.xtmT.ptr && device.z1T.ptr && device.z2T.ptr && device.z3T.ptr &&
           device.u1T.ptr && device.tjT.ptr && device.tvT.ptr && device.twT.ptr && device.valT.ptr && device.outT.ptr;
}

aclnnStatus QueryWorkspace(DeviceCase& device)
{
    return aclnnMaceScSparseCgGetWorkspaceSize(device.xT.ptr, device.xtT.ptr, device.xtmT.ptr, device.z1T.ptr,
                                               device.z2T.ptr, device.z3T.ptr, device.u1T.ptr, device.tjT.ptr,
                                               device.tvT.ptr, device.twT.ptr, device.valT.ptr, device.outT.ptr,
                                               &device.wsSize, &device.executor.ptr);
}

bool Execute(DeviceCase& device, AclContext& context)
{
    return Allocate(device.workspace, device.wsSize) &&
           aclnnMaceScSparseCg(device.workspace.ptr, device.wsSize, device.executor.ptr, context.stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

bool DownloadOutput(const DeviceCase& device, std::vector<float>& actual)
{
    actual.resize(N * C);
    return aclrtMemcpy(actual.data(), actual.size() * sizeof(float), device.outD.ptr, actual.size() * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

double TableValue(const HostData& host, int64_t n, int64_t c, int32_t j)
{
    if (j < D * K1)
    {
        const int32_t i = j / K1;
        const int32_t k = j % K1;
        return static_cast<double>(host.xt[(n * D + i) * C + c]) * static_cast<double>(host.z1[(n * K1 + k) * C + c]);
    }
    return host.z2[(n * K2 + (j - D * K1)) * C + c];
}

double ExpectedElement(const HostData& host, int64_t n, int64_t c)
{
    const int64_t m = n * C + c;
    double sparse = 0.0;
    for (size_t e = 0; e < host.tabJ.size(); ++e)
    {
        const double a = TableValue(host, n, c, host.tabJ[e]);
        sparse += static_cast<double>(host.tabVal[e]) * a * static_cast<double>(host.xtm[host.tabV[e] * M + m]) *
                  static_cast<double>(host.xtm[host.tabW[e] * M + m]);
    }
    double linear = 0.0;
    for (int64_t v = 0; v < D; ++v)
    {
        linear += static_cast<double>(host.u1[v]) * static_cast<double>(host.x[m * D + v]);
    }
    return sparse + static_cast<double>(host.z3[m]) * linear;
}

std::vector<double> BuildExpected(const HostData& host)
{
    std::vector<double> expected(N * C, 0.0);
    for (int64_t n = 0; n < N; ++n)
    {
        for (int64_t c = 0; c < C; ++c)
        {
            const int64_t m = n * C + c;
            expected[m] = ExpectedElement(host, n, c);
        }
    }
    return expected;
}

bool CheckNegativeCases(DeviceCase& device, AclContext& context)
{
    TensorHandle badXt{CreateTensor({N, D - 1, C}, ACL_FLOAT, device.xtD.ptr)};
    ExecutorHandle badExecutor;
    uint64_t invalidWsSize = 0;
    const aclnnStatus badShape = aclnnMaceScSparseCgGetWorkspaceSize(
        device.xT.ptr, badXt.ptr, device.xtmT.ptr, device.z1T.ptr, device.z2T.ptr, device.z3T.ptr, device.u1T.ptr,
        device.tjT.ptr, device.tvT.ptr, device.twT.ptr, device.valT.ptr, device.outT.ptr, &invalidWsSize,
        &badExecutor.ptr);
    if (badShape == ACL_SUCCESS) return false;
    return aclnnMaceScSparseCg(device.workspace.ptr, device.wsSize - 1U, device.executor.ptr, context.stream) !=
           ACL_SUCCESS;
}

bool Run(AclContext& context)
{
    const HostData host = MakeHostData();
    DeviceCase device;
    if (!UploadInputs(host, device) || !CreateTensors(device)) return false;
    if (QueryWorkspace(device) != ACL_SUCCESS) return false;
    std::cout << "public workspace bytes: " << device.wsSize << "\n";
    if (!Execute(device, context)) return false;
    std::vector<float> actual;
    if (!DownloadOutput(device, actual)) return false;

    // Independent folded-equation reference: no A_t/out2 materialization or phase code reuse.
    const std::vector<double> expected = BuildExpected(host);
    if (!Verify("out", actual, expected, 2e-4F)) return false;
    return CheckNegativeCases(device, context);
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context))
    {
        std::cerr << "MaceScSparseCg public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MaceScSparseCg public ACLNN smoke PASSED\n";
    return 0;
}
