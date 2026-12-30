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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_edge_index_coalesce.h"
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

struct RefOut
{
    std::vector<int32_t> outSrc;
    std::vector<int32_t> outDst;
    std::vector<float> outAttr;
    std::vector<int32_t> inverse;
};

RefOut ComputeRef(const std::vector<int32_t>& src, const std::vector<int32_t>& dst, const std::vector<float>& attr,
                  int64_t attrDim, int64_t numNodes)
{
    RefOut ref{};
    const size_t k = src.size();
    ref.inverse.resize(k, 0);
    std::vector<size_t> order(k);
    for (size_t i = 0; i < k; ++i)
    {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const int64_t ka = static_cast<int64_t>(src[a]) * numNodes + static_cast<int64_t>(dst[a]);
        const int64_t kb = static_cast<int64_t>(src[b]) * numNodes + static_cast<int64_t>(dst[b]);
        return ka < kb;
    });
    for (size_t p = 0; p < k; ++p)
    {
        const size_t orig = order[p];
        if (p == 0 || src[orig] != ref.outSrc.back() || dst[orig] != ref.outDst.back())
        {
            ref.outSrc.push_back(src[orig]);
            ref.outDst.push_back(dst[orig]);
            ref.outAttr.resize(ref.outAttr.size() + static_cast<size_t>(attrDim), 0.0F);
        }
        const size_t g = ref.outSrc.size() - 1;
        ref.inverse[orig] = static_cast<int32_t>(g);
        for (int64_t c = 0; c < attrDim; ++c)
        {
            ref.outAttr[g * static_cast<size_t>(attrDim) + static_cast<size_t>(c)] +=
                attr[orig * static_cast<size_t>(attrDim) + static_cast<size_t>(c)];
        }
    }
    return ref;
}

bool ExecAclnn(const aclTensor* src, const aclTensor* dst, const aclTensor* attr, int64_t numNodes, aclTensor* outSrc,
               aclTensor* outDst, aclTensor* outAttr, aclTensor* inverse, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnEdgeIndexCoalesceGetWorkspaceSize(src, dst, attr, numNodes, outSrc, outDst, outAttr, inverse, &wsSize,
                                               &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnEdgeIndexCoalesce(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool CheckFloatRel(const char* name, const std::vector<float>& got, const std::vector<float>& ref)
{
    double diffSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        diffSq += d * d;
        refSq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel = (refSq > 0.0) ? std::sqrt(diffSq / refSq) : std::sqrt(diffSq);
    if (rel > 1e-5)
    {
        std::cerr << "FAIL [" << name << "] out_attr rel=" << rel << '\n';
        return false;
    }
    return true;
}

bool RunCase(const char* name, const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
             const std::vector<float>& attr, int64_t attrDim, int64_t numNodes, aclrtStream stream)
{
    const RefOut ref = ComputeRef(src, dst, attr, attrDim, numNodes);
    const int64_t k = static_cast<int64_t>(src.size());
    const int64_t kp = static_cast<int64_t>(ref.outSrc.size());
    DevTensor<int32_t> srcD, dstD, outSrcD, outDstD, invD;
    DevTensor<float> attrD, outAttrD;
    bool ok = srcD.Init({k}, ACL_INT32, &src) && dstD.Init({k}, ACL_INT32, &dst) &&
              attrD.Init({k, attrDim}, ACL_FLOAT, &attr) && outSrcD.Init({kp}, ACL_INT32, nullptr) &&
              outDstD.Init({kp}, ACL_INT32, nullptr) && outAttrD.Init({kp, attrDim}, ACL_FLOAT, nullptr) &&
              invD.Init({k}, ACL_INT32, nullptr) &&
              ExecAclnn(srcD.tensor, dstD.tensor, attrD.tensor, numNodes, outSrcD.tensor, outDstD.tensor,
                        outAttrD.tensor, invD.tensor, stream);
    std::vector<int32_t> gotSrc(ref.outSrc.size(), 0);
    std::vector<int32_t> gotDst(ref.outDst.size(), 0);
    std::vector<float> gotAttr(ref.outAttr.size(), 0.0F);
    std::vector<int32_t> gotInv(ref.inverse.size(), 0);
    ok = ok && outSrcD.Download(&gotSrc) && outDstD.Download(&gotDst) && outAttrD.Download(&gotAttr) &&
         invD.Download(&gotInv);
    if (!ok || gotSrc != ref.outSrc || gotDst != ref.outDst || gotInv != ref.inverse)
    {
        std::cerr << "FAIL [" << name << "] index mismatch\n";
        return false;
    }
    return CheckFloatRel(name, gotAttr, ref.outAttr);
}

bool RunAllCases(aclrtStream stream)
{
    if (!RunCase("basic_coalesce", {0, 0, 3}, {1, 1, 2}, {1.0F, 2.0F, 5.0F}, 1, 4, stream))
    {
        return false;
    }
    if (!RunCase("empty_edges", {}, {}, {}, 1, 4, stream))
    {
        return false;
    }
    std::vector<int32_t> sSparse(256);
    std::vector<int32_t> dSparse(256);
    std::vector<float> aSparse(256 * 8);
    for (size_t i = 0; i < 256; ++i)
    {
        sSparse[i] = static_cast<int32_t>(((i * 193) % 128) * 8191);
        dSparse[i] = static_cast<int32_t>(((i * 97) % 64) * 16381);
        for (size_t c = 0; c < 8; ++c)
        {
            aSparse[i * 8 + c] = static_cast<float>(static_cast<int32_t>(i % 7) + 1) * 0.25F;
        }
    }
    if (!RunCase("sparse_large_num_nodes", sSparse, dSparse, aSparse, 8, 1048576, stream))
    {
        return false;
    }
    const std::vector<int32_t> sNoAttr = {2, 0, 2, 1, 0};
    const std::vector<int32_t> dNoAttr = {1, 3, 1, 1, 3};
    return RunCase("zero_attr_dim", sNoAttr, dNoAttr, {}, 0, 4, stream);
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
