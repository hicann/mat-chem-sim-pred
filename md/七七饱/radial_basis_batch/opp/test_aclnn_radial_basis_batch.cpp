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
#include <cstdlib>
#include <iostream>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_radial_basis_batch.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

constexpr double kPiD = 3.14159265358979323846;

struct AclEnv
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    bool ready = false;

    explicit AclEnv(int32_t dev) : deviceId(dev)
    {
        ready = (aclInit(nullptr) == ACL_SUCCESS) && (aclrtSetDevice(deviceId) == ACL_SUCCESS) &&
                (aclrtCreateStream(&stream) == ACL_SUCCESS);
    }
    ~AclEnv()
    {
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
    }
};

template <typename T>
struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;

    bool Init(const std::vector<int64_t>& shape, aclDataType dtype, const std::vector<T>* initData)
    {
        int64_t count = 1;
        for (int64_t d : shape)
        {
            count *= d;
        }
        bytes = static_cast<size_t>(count) * sizeof(T);
        const size_t allocBytes = (bytes > 0) ? bytes : 64U;
        if (aclrtMalloc(&ptr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        if (initData != nullptr && bytes > 0 &&
            aclrtMemcpy(ptr, bytes, initData->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
        {
            strides[static_cast<size_t>(i)] =
                strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<T>* out) const
    {
        return bytes == 0 || aclrtMemcpy(out->data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    ~DevTensor()
    {
        if (tensor != nullptr)
        {
            (void)aclDestroyTensor(tensor);
        }
        if (ptr != nullptr)
        {
            (void)aclrtFree(ptr);
        }
    }
};

std::vector<double> ComputeRef(const std::vector<double>& dVals, const std::vector<int32_t>& idx, double rc,
                               double rmin, int64_t nb, int64_t pOrder)
{
    std::vector<double> ref(dVals.size() * static_cast<size_t>(nb), 0.0);
    const double span = rc - rmin;
    const double c0 = std::sqrt((span > 0.0) ? (2.0 / span) : 0.0);
    for (size_t e = 0; e < dVals.size(); ++e)
    {
        if (idx[e] == -1 || dVals[e] >= rc)
        {
            continue;
        }
        const double r = (dVals[e] < rmin) ? rmin : dVals[e];
        const double u = (rc > 0.0) ? std::max(0.0, 1.0 - r / rc) : 0.0;
        const double env = std::pow(u, static_cast<double>(pOrder));
        const double delta = r - rmin;
        for (int64_t j = 0; j < nb; ++j)
        {
            const double nf = static_cast<double>(j + 1);
            const double phi = (delta > 0.0 && span > 0.0)
                                   ? (c0 * std::sin(nf * kPiD * delta / span) / delta)
                                   : ((span > 0.0) ? (c0 * nf * kPiD / span) : 0.0);
            ref[e * static_cast<size_t>(nb) + static_cast<size_t>(j)] = phi * env;
        }
    }
    return ref;
}

bool ExecAclnn(const aclTensor* d, const aclTensor* idx, float rc, float rmin, int64_t nb, int64_t pOrder,
               aclTensor* rbf, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnRadialBasisBatchGetWorkspaceSize(d, idx, rc, rmin, nb, pOrder, rbf, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnRadialBasisBatch(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool CheckRelativeNorm(const char* name, const std::vector<double>& got, const std::vector<double>& ref, double tol)
{
    double err2 = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double diff = got[i] - ref[i];
        err2 += diff * diff;
        norm2 += ref[i] * ref[i];
    }
    const double err = std::sqrt(err2);
    const double norm = std::sqrt(norm2);
    if ((norm == 0.0 && err > 1e-6) || (norm > 0.0 && err / norm > tol))
    {
        std::cerr << "FAIL [" << name << "]: err=" << err << " norm=" << norm << '\n';
        return false;
    }
    return true;
}

bool RunF32Case(const char* name, const std::vector<int64_t>& shape, const std::vector<float>& dHost,
                const std::vector<int32_t>& idxHost, float rc, float rmin, int64_t nb, int64_t pOrder,
                aclrtStream stream)
{
    std::vector<double> dDbl(dHost.size());
    for (size_t i = 0; i < dHost.size(); ++i)
    {
        dDbl[i] = static_cast<double>(dHost[i]);
    }
    const std::vector<double> ref = ComputeRef(dDbl, idxHost, rc, rmin, nb, pOrder);
    std::vector<int64_t> outShape = shape;
    outShape.push_back(nb);

    DevTensor<float> dD, rbfD;
    DevTensor<int32_t> idxD;
    bool ok = dD.Init(shape, ACL_FLOAT, &dHost) && idxD.Init(shape, ACL_INT32, &idxHost) &&
              rbfD.Init(outShape, ACL_FLOAT, nullptr) &&
              ExecAclnn(dD.tensor, idxD.tensor, rc, rmin, nb, pOrder, rbfD.tensor, stream);
    std::vector<float> gotF(ref.size(), 0.0F);
    ok = ok && rbfD.Download(&gotF);
    if (!ok)
    {
        return false;
    }
    std::vector<double> gotD(gotF.size());
    for (size_t i = 0; i < gotF.size(); ++i)
    {
        gotD[i] = static_cast<double>(gotF[i]);
    }
    return CheckRelativeNorm(name, gotD, ref, 1e-5);
}

bool RunF16Case(const char* name, const std::vector<int64_t>& shape, const std::vector<float>& dFloat,
                const std::vector<int32_t>& idxHost, float rc, float rmin, int64_t nb, int64_t pOrder,
                aclrtStream stream)
{
    std::vector<aclFloat16> dHalf(dFloat.size());
    std::vector<double> dDbl(dFloat.size());
    for (size_t i = 0; i < dFloat.size(); ++i)
    {
        dHalf[i] = aclFloatToFloat16(dFloat[i]);
        dDbl[i] = static_cast<double>(aclFloat16ToFloat(dHalf[i]));
    }
    const std::vector<double> ref = ComputeRef(dDbl, idxHost, rc, rmin, nb, pOrder);
    std::vector<int64_t> outShape = shape;
    outShape.push_back(nb);

    DevTensor<aclFloat16> dD, rbfD;
    DevTensor<int32_t> idxD;
    bool ok = dD.Init(shape, ACL_FLOAT16, &dHalf) && idxD.Init(shape, ACL_INT32, &idxHost) &&
              rbfD.Init(outShape, ACL_FLOAT16, nullptr) &&
              ExecAclnn(dD.tensor, idxD.tensor, rc, rmin, nb, pOrder, rbfD.tensor, stream);
    std::vector<aclFloat16> gotH(ref.size(), 0);
    ok = ok && rbfD.Download(&gotH);
    if (!ok)
    {
        return false;
    }
    std::vector<double> gotD(gotH.size());
    for (size_t i = 0; i < gotH.size(); ++i)
    {
        gotD[i] = static_cast<double>(aclFloat16ToFloat(gotH[i]));
    }
    return CheckRelativeNorm(name, gotD, ref, 1e-3);
}

bool CheckInvalidRejected()
{
    const std::vector<float> d(8, 2.0F);
    const std::vector<int32_t> idx(8, 0);
    DevTensor<float> dD, rbfD;
    DevTensor<int32_t> idxD;
    if (!dD.Init({1, 2, 4}, ACL_FLOAT, &d) || !idxD.Init({1, 2, 4}, ACL_INT32, &idx) ||
        !rbfD.Init({1, 2, 4, 8}, ACL_FLOAT, nullptr))
    {
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnRadialBasisBatchGetWorkspaceSize(dD.tensor, idxD.tensor, 5.0F, 0.5F, 8, 3, rbfD.tensor, &wsSize,
                                                 &executor) != ACL_SUCCESS;
}

bool RunAllCases(aclrtStream stream)
{
    const std::vector<float> dEdge = {0.05F, 0.5F, 0.5000001F, 2.0F, 4.999999F, 5.0F, 5.5F, 3.25F};
    const std::vector<int32_t> idxEdge = {0, 1, 2, 3, 4, 5, 6, -1};
    if (!RunF32Case("boundary_p5", {1, 2, 4}, dEdge, idxEdge, 5.0F, 0.5F, 8, 5, stream) ||
        !RunF32Case("boundary_p4", {1, 2, 4}, dEdge, idxEdge, 5.0F, 0.5F, 8, 4, stream))
    {
        return false;
    }
    const std::vector<float> dZero(32, 6.2F);
    const std::vector<int32_t> idxZero(32, 0);
    if (!RunF32Case("all_cutoff_zero", {1, 4, 8}, dZero, idxZero, 5.0F, 0.5F, 8, 5, stream))
    {
        return false;
    }
    std::vector<float> dUnaligned(3 * 7 * 13);
    std::vector<int32_t> idxUnaligned(3 * 7 * 13, 0);
    for (size_t i = 0; i < dUnaligned.size(); ++i)
    {
        dUnaligned[i] = 0.4F + static_cast<float>(i % 47) * 0.11F;
        if ((i % 9U) == 0U)
        {
            idxUnaligned[i] = -1;
        }
    }
    return RunF32Case("unaligned_k13_nb13", {3, 7, 13}, dUnaligned, idxUnaligned, 5.0F, 0.5F, 13, 5, stream) &&
           RunF16Case("fp16_nb16_rc8", {2, 16, 8}, std::vector<float>(256, 2.75F), std::vector<int32_t>(256, 1), 8.0F,
                      0.5F, 16, 5, stream) &&
           CheckInvalidRejected();
}

}  // namespace

int main(int argc, char** argv)
{
    int32_t deviceId = 0;
    const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE");
    if (envDev != nullptr && envDev[0] != '\0')
    {
        deviceId = std::atoi(envDev);
    }
    else if (argc > 1)
    {
        deviceId = std::atoi(argv[1]);
    }
    AclEnv env(deviceId);
    if (!env.ready || !RunAllCases(env.stream))
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
