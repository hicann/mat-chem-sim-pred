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
#if __has_include("aclnn_mace_sc_bwd.h")
#include "aclnn_mace_sc_bwd.h"
#else
#include "op_host/mace_sc_bwd_host.h"
#endif

using namespace mace_off_smoke;
namespace
{
constexpr int64_t N = 2;
constexpr int64_t D = 16;
constexpr int64_t K1 = 23;
constexpr int64_t K2 = 4;
constexpr int64_t C = 96;
constexpr int64_t M = N * C;

struct SmokeCase
{
    SmokeCase() : go(M), x(N * C * D), z1(N * K1 * C), z2(N * K2 * C), z3(M), u1(D) {}

    std::vector<float> go;
    std::vector<float> x;
    std::vector<float> z1;
    std::vector<float> z2;
    std::vector<float> z3;
    std::vector<float> u1;
    // Unpadded, non-diagonal entries exercise preparation and all gradient chains.
    std::vector<int32_t> tabJ{0, 25, 367};
    std::vector<int32_t> tabP{0, 35, 254};
    std::vector<float> tabV{0.5F, -0.25F, 0.75F};
    std::vector<int32_t> tab2K{1, 3};
    std::vector<int32_t> tab2P{69, 103};
    std::vector<float> tab2V{0.125F, -0.5F};
};

SmokeCase BuildCase()
{
    SmokeCase input;
    for (int64_t m = 0; m < M; ++m)
    {
        input.go[m] = static_cast<float>(static_cast<int>(m % 13) - 6) * 0.01F;
        input.z3[m] = static_cast<float>(static_cast<int>(m % 11) - 5) * 0.015F;
    }
    for (size_t i = 0; i < input.x.size(); ++i) input.x[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.005F;
    for (size_t i = 0; i < input.z1.size(); ++i) input.z1[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.01F;
    for (size_t i = 0; i < input.z2.size(); ++i) input.z2[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.01F;
    for (int64_t d = 0; d < D; ++d) input.u1[d] = static_cast<float>(d - 7) * 0.02F;
    return input;
}

struct ReferenceAccessor
{
    const SmokeCase& input;

    double xAt(int64_t d, int64_t m) const
    {
        const int64_t n = m / C;
        const int64_t c = m % C;
        return input.x[(n * C + c) * D + d];
    }

    double z1At(int64_t k, int64_t m) const
    {
        const int64_t n = m / C;
        const int64_t c = m % C;
        return input.z1[(n * K1 + k) * C + c];
    }

    double z2At(int64_t k, int64_t m) const
    {
        const int64_t n = m / C;
        const int64_t c = m % C;
        return input.z2[(n * K2 + k) * C + c];
    }
};

struct ReferenceWork
{
    ReferenceWork() : out2(D * M, 0.0), t2(D * M, 0.0), t3(D * M, 0.0), reference(D * M, 0.0) {}
    std::vector<double> out2;
    std::vector<double> t2;
    std::vector<double> t3;
    std::vector<double> reference;
};

void AccumulateU3(const SmokeCase& input, ReferenceWork& work)
{
    const ReferenceAccessor value{input};
    for (size_t e = 0; e < input.tabJ.size(); ++e)
    {
        const int64_t i = input.tabJ[e] / K1;
        const int64_t k = input.tabJ[e] % K1;
        const int64_t w = input.tabP[e] / D;
        const int64_t v = input.tabP[e] % D;
        const double coefficient = input.tabV[e];
        for (int64_t m = 0; m < M; ++m)
        {
            const double q = input.go[m] * value.z1At(k, m) * value.xAt(w, m) * coefficient;
            work.t2[i * M + m] += q * value.xAt(v, m);
            work.t3[v * M + m] += q * value.xAt(i, m);
            work.out2[w * M + m] += coefficient * value.xAt(i, m) * value.z1At(k, m) * value.xAt(v, m);
        }
    }
}

void AccumulateU2(const SmokeCase& input, ReferenceWork& work)
{
    const ReferenceAccessor value{input};
    for (size_t e = 0; e < input.tab2K.size(); ++e)
    {
        const int64_t k = input.tab2K[e];
        const int64_t w = input.tab2P[e] / D;
        const int64_t v = input.tab2P[e] % D;
        const double coefficient = input.tab2V[e];
        for (int64_t m = 0; m < M; ++m)
        {
            work.out2[w * M + m] += coefficient * value.z2At(k, m) * value.xAt(v, m);
            work.t3[v * M + m] += coefficient * input.go[m] * value.xAt(w, m) * value.z2At(k, m);
        }
    }
}

void MergeReference(const SmokeCase& input, ReferenceWork& work)
{
    for (int64_t d = 0; d < D; ++d)
    {
        for (int64_t m = 0; m < M; ++m)
        {
            const double t1 = input.go[m] * (work.out2[d * M + m] + input.u1[d] * input.z3[m]);
            work.reference[d * M + m] = t1 + work.t2[d * M + m] + work.t3[d * M + m];
        }
    }
}

std::vector<double> CpuReference(const SmokeCase& input)
{
    ReferenceWork work;
    AccumulateU3(input, work);
    AccumulateU2(input, work);
    MergeReference(input, work);
    return work.reference;
}

struct DeviceCase
{
    // Buffers precede handles so handles are destroyed first.
    DeviceBuffer goD, xD, z1D, z2D, z3D, u1D;
    DeviceBuffer tabJD, tabPD, tabVD, tab2KD, tab2PD, tab2VD, gxtD;
    TensorHandle goT, xT, z1T, z2T, z3T, u1T;
    TensorHandle tabJT, tabPT, tabVT, tab2KT, tab2PT, tab2VT, gxtT;
};

bool UploadInputs(const SmokeCase& input, DeviceCase& device)
{
    return Upload(device.goD, input.go, input.go.size()) && Upload(device.xD, input.x, input.x.size()) &&
           Upload(device.z1D, input.z1, input.z1.size()) && Upload(device.z2D, input.z2, input.z2.size()) &&
           Upload(device.z3D, input.z3, input.z3.size()) && Upload(device.u1D, input.u1, input.u1.size()) &&
           Upload(device.tabJD, input.tabJ, input.tabJ.size()) && Upload(device.tabPD, input.tabP, input.tabP.size()) &&
           Upload(device.tabVD, input.tabV, input.tabV.size()) &&
           Upload(device.tab2KD, input.tab2K, input.tab2K.size()) &&
           Upload(device.tab2PD, input.tab2P, input.tab2P.size()) &&
           Upload(device.tab2VD, input.tab2V, input.tab2V.size()) && Allocate(device.gxtD, D * M * sizeof(float));
}

void CreateTensors(DeviceCase& device)
{
    device.goT.ptr = CreateTensor({N, C}, ACL_FLOAT, device.goD.ptr);
    device.xT.ptr = CreateTensor({N, C, D}, ACL_FLOAT, device.xD.ptr);
    device.z1T.ptr = CreateTensor({N, K1, C}, ACL_FLOAT, device.z1D.ptr);
    device.z2T.ptr = CreateTensor({N, K2, C}, ACL_FLOAT, device.z2D.ptr);
    device.z3T.ptr = CreateTensor({N, C}, ACL_FLOAT, device.z3D.ptr);
    device.u1T.ptr = CreateTensor({D}, ACL_FLOAT, device.u1D.ptr);
    device.tabJT.ptr = CreateTensor({3}, ACL_INT32, device.tabJD.ptr);
    device.tabPT.ptr = CreateTensor({3}, ACL_INT32, device.tabPD.ptr);
    device.tabVT.ptr = CreateTensor({3}, ACL_FLOAT, device.tabVD.ptr);
    device.tab2KT.ptr = CreateTensor({2}, ACL_INT32, device.tab2KD.ptr);
    device.tab2PT.ptr = CreateTensor({2}, ACL_INT32, device.tab2PD.ptr);
    device.tab2VT.ptr = CreateTensor({2}, ACL_FLOAT, device.tab2VD.ptr);
    device.gxtT.ptr = CreateTensor({D, M}, ACL_FLOAT, device.gxtD.ptr);
}

bool ValidTensors(const DeviceCase& device)
{
    return device.goT.ptr && device.xT.ptr && device.z1T.ptr && device.z2T.ptr && device.z3T.ptr && device.u1T.ptr &&
           device.tabJT.ptr && device.tabPT.ptr && device.tabVT.ptr && device.tab2KT.ptr && device.tab2PT.ptr &&
           device.tab2VT.ptr && device.gxtT.ptr;
}

bool PrepareDeviceCase(const SmokeCase& input, DeviceCase& device)
{
    if (!UploadInputs(input, device)) return false;
    CreateTensors(device);
    return ValidTensors(device);
}

bool ExecuteValidCase(AclContext& context, DeviceCase& device, DeviceBuffer& workspace, ExecutorHandle& executor,
                      uint64_t& workspaceSize)
{
    if (aclnnMaceScBwdGetWorkspaceSize(device.goT.ptr, device.xT.ptr, device.z1T.ptr, device.z2T.ptr, device.z3T.ptr,
                                       device.u1T.ptr, device.tabJT.ptr, device.tabPT.ptr, device.tabVT.ptr,
                                       device.tab2KT.ptr, device.tab2PT.ptr, device.tab2VT.ptr, device.gxtT.ptr,
                                       &workspaceSize, &executor.ptr) != ACL_SUCCESS ||
        workspaceSize == 0)
    {
        return false;
    }
    std::cout << "public workspace bytes: " << workspaceSize << "\n";
    return Allocate(workspace, workspaceSize) &&
           aclnnMaceScBwd(workspace.ptr, workspaceSize, executor.ptr, context.stream) == ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

bool VerifyOutput(const SmokeCase& input, const DeviceCase& device)
{
    std::vector<float> actual(D * M);
    if (aclrtMemcpy(actual.data(), actual.size() * sizeof(float), device.gxtD.ptr, actual.size() * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return false;
    }
    return Verify("gxt", actual, CpuReference(input));
}

bool CheckBadShape(DeviceCase& device)
{
    TensorHandle badZ2{CreateTensor({N, K2, C - 1}, ACL_FLOAT, device.z2D.ptr)};
    ExecutorHandle badExecutor;
    uint64_t badWorkspaceSize = 0;
    return aclnnMaceScBwdGetWorkspaceSize(device.goT.ptr, device.xT.ptr, device.z1T.ptr, badZ2.ptr, device.z3T.ptr,
                                          device.u1T.ptr, device.tabJT.ptr, device.tabPT.ptr, device.tabVT.ptr,
                                          device.tab2KT.ptr, device.tab2PT.ptr, device.tab2VT.ptr, device.gxtT.ptr,
                                          &badWorkspaceSize, &badExecutor.ptr) != ACL_SUCCESS;
}

bool CheckNonContiguousInput(DeviceCase& device)
{
    const int64_t goDims[] = {N, C};
    const int64_t goStrides[] = {1, N};
    TensorHandle view{aclCreateTensor(goDims, 2, ACL_FLOAT, goStrides, 0, ACL_FORMAT_ND, goDims, 2, device.goD.ptr)};
    ExecutorHandle viewExecutor;
    uint64_t workspaceSize = 0;
    return view.ptr && aclnnMaceScBwdGetWorkspaceSize(
                           view.ptr, device.xT.ptr, device.z1T.ptr, device.z2T.ptr, device.z3T.ptr, device.u1T.ptr,
                           device.tabJT.ptr, device.tabPT.ptr, device.tabVT.ptr, device.tab2KT.ptr, device.tab2PT.ptr,
                           device.tab2VT.ptr, device.gxtT.ptr, &workspaceSize, &viewExecutor.ptr) != ACL_SUCCESS;
}

bool CheckNonContiguousOutput(DeviceCase& device)
{
    const int64_t outDims[] = {D, M};
    const int64_t outStrides[] = {1, D};
    TensorHandle view{
        aclCreateTensor(outDims, 2, ACL_FLOAT, outStrides, 0, ACL_FORMAT_ND, outDims, 2, device.gxtD.ptr)};
    ExecutorHandle viewExecutor;
    uint64_t workspaceSize = 0;
    return view.ptr &&
           aclnnMaceScBwdGetWorkspaceSize(device.goT.ptr, device.xT.ptr, device.z1T.ptr, device.z2T.ptr, device.z3T.ptr,
                                          device.u1T.ptr, device.tabJT.ptr, device.tabPT.ptr, device.tabVT.ptr,
                                          device.tab2KT.ptr, device.tab2PT.ptr, device.tab2VT.ptr, view.ptr,
                                          &workspaceSize, &viewExecutor.ptr) != ACL_SUCCESS;
}

bool CheckNegativeCases(AclContext& context, DeviceCase& device, DeviceBuffer& workspace, uint64_t workspaceSize,
                        ExecutorHandle& executor)
{
    if (!CheckBadShape(device) || !CheckNonContiguousInput(device) || !CheckNonContiguousOutput(device)) return false;
    std::cout << "non-contiguous input/output rejected\n";
    return aclnnMaceScBwd(workspace.ptr, workspaceSize - 1, executor.ptr, context.stream) != ACL_SUCCESS;
}

bool Run(AclContext& context)
{
    const SmokeCase input = BuildCase();
    DeviceCase device;
    if (!PrepareDeviceCase(input, device)) return false;
    DeviceBuffer workspace;
    ExecutorHandle executor;
    uint64_t workspaceSize = 0;
    return ExecuteValidCase(context, device, workspace, executor, workspaceSize) && VerifyOutput(input, device) &&
           CheckNegativeCases(context, device, workspace, workspaceSize, executor);
}
}  // namespace

int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context))
    {
        std::cerr << "MaceScBwd public ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MaceScBwd public ACLNN smoke PASSED\n";
    return 0;
}
