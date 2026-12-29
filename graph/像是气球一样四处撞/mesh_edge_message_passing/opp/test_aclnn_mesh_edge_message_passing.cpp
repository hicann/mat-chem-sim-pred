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
#include "aclnn_mesh_edge_message_passing.h"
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

struct CaseSpec
{
    const char* name;
    int64_t n;
    int64_t e;
    int64_t dn;
    int64_t de;
    int64_t act;
    bool residual;
};

float ApplyActHost(float v, int64_t act)
{
    return (act == 0) ? ((v > 0.0F) ? v : 0.0F) : std::tanh(v);
}

void ComputeEdgeRef(const CaseSpec& c, const std::vector<float>& node, const std::vector<int32_t>& idx,
                    const std::vector<float>& ea, const std::vector<float>& we, const std::vector<float>& be,
                    std::vector<float>* edgeOut, std::vector<float>* agg)
{
    edgeOut->assign(static_cast<size_t>(c.e * c.de), 0.0F);
    agg->assign(static_cast<size_t>(c.n * c.de), 0.0F);
    const int64_t inW = 2 * c.dn + c.de;
    std::vector<float> ein(static_cast<size_t>(inW), 0.0F);
    for (int64_t e = 0; e < c.e; ++e)
    {
        const int64_t s = idx[static_cast<size_t>(e)];
        const int64_t d = idx[static_cast<size_t>(c.e + e)];
        for (int64_t i = 0; i < c.dn; ++i)
        {
            ein[static_cast<size_t>(i)] = node[static_cast<size_t>(s * c.dn + i)];
            ein[static_cast<size_t>(c.dn + i)] = node[static_cast<size_t>(d * c.dn + i)];
        }
        for (int64_t i = 0; i < c.de; ++i)
        {
            ein[static_cast<size_t>(2 * c.dn + i)] = ea[static_cast<size_t>(e * c.de + i)];
        }
        for (int64_t j = 0; j < c.de; ++j)
        {
            float acc = be[static_cast<size_t>(j)];
            for (int64_t k = 0; k < inW; ++k)
            {
                acc += ein[static_cast<size_t>(k)] * we[static_cast<size_t>(k * c.de + j)];
            }
            const float val = ApplyActHost(acc, c.act);
            (*edgeOut)[static_cast<size_t>(e * c.de + j)] = val;
            (*agg)[static_cast<size_t>(d * c.de + j)] += val;
        }
    }
}

void ComputeNodeRef(const CaseSpec& c, const std::vector<float>& node, const std::vector<float>& agg,
                    const std::vector<float>& wn, const std::vector<float>& bn, std::vector<float>* nodeOut)
{
    nodeOut->assign(static_cast<size_t>(c.n * c.dn), 0.0F);
    const int64_t inW = c.dn + c.de;
    std::vector<float> hin(static_cast<size_t>(inW), 0.0F);
    for (int64_t n = 0; n < c.n; ++n)
    {
        for (int64_t i = 0; i < c.dn; ++i)
        {
            hin[static_cast<size_t>(i)] = node[static_cast<size_t>(n * c.dn + i)];
        }
        for (int64_t i = 0; i < c.de; ++i)
        {
            hin[static_cast<size_t>(c.dn + i)] = agg[static_cast<size_t>(n * c.de + i)];
        }
        for (int64_t j = 0; j < c.dn; ++j)
        {
            float acc = bn[static_cast<size_t>(j)];
            for (int64_t k = 0; k < inW; ++k)
            {
                acc += hin[static_cast<size_t>(k)] * wn[static_cast<size_t>(k * c.dn + j)];
            }
            const float inc = ApplyActHost(acc, c.act);
            (*nodeOut)[static_cast<size_t>(n * c.dn + j)] = c.residual ? (node[static_cast<size_t>(n * c.dn + j)] + inc) : inc;
        }
    }
}

bool CheckRelativeNorm(const char* name, const char* tag, const std::vector<float>& got, const std::vector<float>& ref)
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
        std::cerr << "FAIL [" << name << "] " << tag << " rel=" << rel << '\n';
        return false;
    }
    return true;
}

bool ExecAclnn(const aclTensor* node, const aclTensor* idx, const aclTensor* ea, const aclTensor* we,
               const aclTensor* be, const aclTensor* wn, const aclTensor* bn, int64_t act, bool residual,
               aclTensor* nodeOut, aclTensor* edgeOut, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnMeshEdgeMessagePassingGetWorkspaceSize(node, idx, ea, we, be, wn, bn, act, residual, nodeOut, edgeOut,
                                                    &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnMeshEdgeMessagePassing(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

struct HostCaseData
{
    std::vector<float> node, ea, we, be, wn, bn;
    std::vector<int32_t> idx;
};

HostCaseData BuildCaseData(const CaseSpec& c)
{
    HostCaseData d{};
    d.node.resize(static_cast<size_t>(c.n * c.dn));
    d.idx.resize(static_cast<size_t>(2 * c.e));
    d.ea.resize(static_cast<size_t>(c.e * c.de));
    d.we.resize(static_cast<size_t>((2 * c.dn + c.de) * c.de));
    d.be.resize(static_cast<size_t>(c.de));
    d.wn.resize(static_cast<size_t>((c.dn + c.de) * c.dn));
    d.bn.resize(static_cast<size_t>(c.dn));
    for (size_t i = 0; i < d.node.size(); ++i)
    {
        d.node[i] = std::sin(static_cast<float>(i + 1) * 0.13F) * 0.5F;
    }
    for (int64_t e = 0; e < c.e; ++e)
    {
        d.idx[static_cast<size_t>(e)] = static_cast<int32_t>((e * 7 + 1) % c.n);
        d.idx[static_cast<size_t>(c.e + e)] =
            (c.n > 3 && e % 11 == 0) ? 0 : static_cast<int32_t>((e * 5 + 2) % (c.n - 1));
    }
    for (size_t i = 0; i < d.ea.size(); ++i)
    {
        d.ea[i] = std::cos(static_cast<float>(i + 3) * 0.11F) * 0.4F;
    }
    for (size_t i = 0; i < d.we.size(); ++i)
    {
        d.we[i] = std::sin(static_cast<float>(i + 5) * 0.07F) * 0.15F;
    }
    for (size_t i = 0; i < d.be.size(); ++i)
    {
        d.be[i] = static_cast<float>(static_cast<int64_t>(i % 5) - 2) * 0.05F;
    }
    for (size_t i = 0; i < d.wn.size(); ++i)
    {
        d.wn[i] = std::cos(static_cast<float>(i + 7) * 0.09F) * 0.15F;
    }
    for (size_t i = 0; i < d.bn.size(); ++i)
    {
        d.bn[i] = static_cast<float>(static_cast<int64_t>(i % 7) - 3) * 0.04F;
    }
    return d;
}

bool RunCase(const CaseSpec& c, aclrtStream stream)
{
    const HostCaseData d = BuildCaseData(c);
    std::vector<float> refEdge, agg, refNode;
    ComputeEdgeRef(c, d.node, d.idx, d.ea, d.we, d.be, &refEdge, &agg);
    ComputeNodeRef(c, d.node, agg, d.wn, d.bn, &refNode);

    DevTensor<float> nodeD, eaD, weD, beD, wnD, bnD, nodeOutD, edgeOutD;
    DevTensor<int32_t> idxD;
    bool ok = nodeD.Init({c.n, c.dn}, ACL_FLOAT, &d.node) && idxD.Init({2, c.e}, ACL_INT32, &d.idx) &&
              eaD.Init({c.e, c.de}, ACL_FLOAT, &d.ea) && weD.Init({2 * c.dn + c.de, c.de}, ACL_FLOAT, &d.we) &&
              beD.Init({c.de}, ACL_FLOAT, &d.be) && wnD.Init({c.dn + c.de, c.dn}, ACL_FLOAT, &d.wn) &&
              bnD.Init({c.dn}, ACL_FLOAT, &d.bn) && nodeOutD.Init({c.n, c.dn}, ACL_FLOAT, nullptr) &&
              edgeOutD.Init({c.e, c.de}, ACL_FLOAT, nullptr);
    ok = ok && ExecAclnn(nodeD.tensor, idxD.tensor, eaD.tensor, weD.tensor, beD.tensor, wnD.tensor, bnD.tensor, c.act,
                         c.residual, nodeOutD.tensor, edgeOutD.tensor, stream);
    std::vector<float> gotNode(refNode.size(), 0.0F);
    std::vector<float> gotEdge(refEdge.size(), 0.0F);
    ok = ok && nodeOutD.Download(&gotNode) && edgeOutD.Download(&gotEdge);
    return ok && CheckRelativeNorm(c.name, "edge_out", gotEdge, refEdge) &&
           CheckRelativeNorm(c.name, "node_out", gotNode, refNode);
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
    const CaseSpec cases[] = {
        {"small_unaligned_relu", 12, 24, 36, 20, 0, true},
        {"single_edge_min", 2, 1, 2, 1, 0, true},
        {"multicore_tanh_no_res", 96, 384, 32, 32, 1, false},
        {"multicore_relu_res", 128, 512, 64, 64, 0, true},
    };
    if (!env.ready)
    {
        return 1;
    }
    for (const CaseSpec& c : cases)
    {
        if (!RunCase(c, env.stream))
        {
            return 1;
        }
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
