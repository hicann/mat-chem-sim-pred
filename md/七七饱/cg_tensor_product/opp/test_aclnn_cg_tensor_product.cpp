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
#include "aclnn_cg_tensor_product.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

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

double DotCgPathElem(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& w,
                     int64_t wBase, int64_t aBase, int64_t bBase, int64_t d1, int64_t d2)
{
    double acc = 0.0;
    for (int64_t m1 = 0; m1 < d1; ++m1)
    {
        const double av = a[static_cast<size_t>(aBase + m1)];
        for (int64_t m2 = 0; m2 < d2; ++m2)
        {
            const double wv = w[static_cast<size_t>(wBase + m1 * d2 + m2)];
            const double bv = b[static_cast<size_t>(bBase + m2)];
            acc += wv * av * bv;
        }
    }
    return acc;
}

std::vector<double> ComputeRef(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& w,
                               const std::vector<int32_t>& path, int64_t rows, int64_t pNum, int64_t wLoDim,
                               int64_t d1, int64_t d2, int64_t outW)
{
    std::vector<double> ref(static_cast<size_t>(rows * outW), 0.0);
    const int64_t pStride = wLoDim * d1 * d2;
    for (int64_t p = 0; p < pNum; ++p)
    {
        const int64_t mOut = 2 * path[static_cast<size_t>(p * 4 + 0)] + 1;
        const int64_t oa = path[static_cast<size_t>(p * 4 + 1)];
        const int64_t ob = path[static_cast<size_t>(p * 4 + 2)];
        const int64_t oo = path[static_cast<size_t>(p * 4 + 3)];
        for (int64_t r = 0; r < rows; ++r)
        {
            for (int64_t mo = 0; mo < mOut; ++mo)
            {
                const int64_t wBase = p * pStride + mo * d1 * d2;
                ref[static_cast<size_t>(r * outW + oo + mo)] +=
                    DotCgPathElem(a, b, w, wBase, r * d1 + oa, r * d2 + ob, d1, d2);
            }
        }
    }
    return ref;
}

bool ExecAclnn(const aclTensor* a, const aclTensor* b, const aclTensor* w, const aclTensor* path, int64_t l1,
               int64_t l2, aclTensor* out, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnCgTensorProductGetWorkspaceSize(a, b, w, path, l1, l2, out, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnCgTensorProduct(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

void FillDeterministicInputs(int64_t rows, int64_t d1, int64_t d2, int64_t pNum, int64_t wLoDim,
                             std::vector<float>* hostA, std::vector<float>* hostB, std::vector<float>* hostW)
{
    hostA->resize(static_cast<size_t>(rows * d1));
    hostB->resize(static_cast<size_t>(rows * d2));
    hostW->resize(static_cast<size_t>(pNum * wLoDim * d1 * d2));
    for (size_t i = 0; i < hostA->size(); ++i)
    {
        (*hostA)[i] = static_cast<float>(static_cast<int32_t>(i % 11) - 5) * 0.25F;
    }
    for (size_t i = 0; i < hostB->size(); ++i)
    {
        (*hostB)[i] = static_cast<float>(static_cast<int32_t>(i % 13) - 6) * 0.2F;
    }
    for (size_t i = 0; i < hostW->size(); ++i)
    {
        (*hostW)[i] = static_cast<float>(static_cast<int32_t>(i % 17) - 8) * 0.1F;
    }
}

bool CheckRelNorm(const char* name, const std::vector<float>& got, const std::vector<double>& ref)
{
    double err2 = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double diff = static_cast<double>(got[i]) - ref[i];
        err2 += diff * diff;
        norm2 += ref[i] * ref[i];
    }
    const double err = std::sqrt(err2);
    const double norm = std::sqrt(norm2);
    if ((norm == 0.0 && err > 1e-6) || (norm > 0.0 && err / norm > 1e-5))
    {
        std::cerr << "FAIL [" << name << "]: err=" << err << " norm=" << norm << '\n';
        return false;
    }
    return true;
}

bool RunCase(const char* name, const std::vector<int64_t>& leadShape, int64_t l1, int64_t l2, int64_t wLoDim,
             const std::vector<int32_t>& path, int64_t outW, aclrtStream stream)
{
    int64_t rows = 1;
    for (int64_t d : leadShape)
    {
        rows *= d;
    }
    const int64_t d1 = 2 * l1 + 1;
    const int64_t d2 = 2 * l2 + 1;
    const int64_t pNum = static_cast<int64_t>(path.size()) / 4;
    std::vector<float> hostA, hostB, hostW;
    FillDeterministicInputs(rows, d1, d2, pNum, wLoDim, &hostA, &hostB, &hostW);
    const std::vector<double> ref = ComputeRef(hostA, hostB, hostW, path, rows, pNum, wLoDim, d1, d2, outW);

    std::vector<int64_t> aShape = leadShape;
    std::vector<int64_t> bShape = leadShape;
    std::vector<int64_t> oShape = leadShape;
    aShape.push_back(d1);
    bShape.push_back(d2);
    oShape.push_back(outW);
    DevTensor<float> aD, bD, wD, oD;
    DevTensor<int32_t> pD;
    const std::vector<int64_t> pShape = {pNum, 4};
    bool ok = aD.Init(aShape, ACL_FLOAT, &hostA) && bD.Init(bShape, ACL_FLOAT, &hostB) &&
              wD.Init({pNum, wLoDim, d1, d2}, ACL_FLOAT, &hostW) && pD.Init(pShape, ACL_INT32, &path) &&
              oD.Init(oShape, ACL_FLOAT, nullptr) &&
              ExecAclnn(aD.tensor, bD.tensor, wD.tensor, pD.tensor, l1, l2, oD.tensor, stream);
    std::vector<float> got(ref.size(), 0.0F);
    return ok && oD.Download(&got) && CheckRelNorm(name, got, ref);
}

bool CheckInvalidRejected()
{
    const std::vector<float> a(3, 1.0F);
    const std::vector<float> w(9, 1.0F);
    const std::vector<int32_t> p = {0, 0, 0, 0};
    DevTensor<float> aD, bD, wD, oD;
    DevTensor<int32_t> pD;
    if (!aD.Init({1, 3}, ACL_FLOAT, &a) || !bD.Init({1, 3}, ACL_FLOAT, &a) ||
        !wD.Init({1, 1, 3, 3}, ACL_FLOAT, &w) || !pD.Init({1, 4}, ACL_INT32, &p) || !oD.Init({1, 1}, ACL_FLOAT, nullptr))
    {
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnCgTensorProductGetWorkspaceSize(aD.tensor, bD.tensor, wD.tensor, pD.tensor, 4, 1, oD.tensor, &wsSize,
                                                &executor) != ACL_SUCCESS;
}

bool RunAllCases(aclrtStream stream)
{
    if (!RunCase("scalar_l0", {1, 1}, 0, 0, 1, {0, 0, 0, 0}, 1, stream) ||
        !RunCase("empty_paths", {4}, 1, 0, 3, {}, 0, stream) ||
        !RunCase("disjoint_l0_l2", {2, 8}, 1, 1, 5, {0, 0, 0, 0, 2, 0, 0, 1}, 6, stream) ||
        !RunCase("multi_path_sum", {177}, 1, 1, 5,
                 {0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 4, 2, 0, 0, 4}, 9, stream))
    {
        return false;
    }
    std::vector<int32_t> p3;
    for (int32_t i = 0; i < 16; ++i)
    {
        const int32_t lo = i % 5;
        const int32_t oo = lo * lo;
        p3.insert(p3.end(), {lo, 0, 0, oo});
    }
    return RunCase("high_order_l3", {256}, 3, 3, 9, p3, 25, stream) && CheckInvalidRejected();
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
