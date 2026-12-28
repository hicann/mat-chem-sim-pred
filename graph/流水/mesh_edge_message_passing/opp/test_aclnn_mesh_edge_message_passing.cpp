/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mesh_edge_message_passing.h"
#include "../../../../common/inc/opp_smoke.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct MeshCaseData
{
    std::vector<float> node;
    std::vector<int32_t> ei;
    std::vector<float> ea;
    std::vector<float> we;
    std::vector<float> be;
    std::vector<float> wn;
    std::vector<float> bn;
    std::vector<float> expEo;
    std::vector<float> expNo;
};

static void InitCaseInputs(MeshCaseData& d, int64_t n, int64_t e, int64_t dn, int64_t de)
{
    if (n == 0 || n < 0 || dn + de <= 0)
    {
        return;
    }
    d.node.resize(static_cast<size_t>(n * dn));
    d.ei.resize(static_cast<size_t>(2 * e));
    d.ea.resize(static_cast<size_t>(e * de));
    d.we.resize(static_cast<size_t>((2 * dn + de) * de));
    d.be.resize(static_cast<size_t>(de));
    d.wn.resize(static_cast<size_t>((dn + de) * dn));
    d.bn.resize(static_cast<size_t>(dn));

    for (size_t i = 0; i < d.node.size(); ++i) { d.node[i] = 0.2F * static_cast<float>(std::sin(i * 0.17 + 0.1)); }
    for (int64_t k = 0; k < e; ++k)
    {
        d.ei[static_cast<size_t>(k)] = static_cast<int32_t>((k * 7 + 1) % n);
        d.ei[static_cast<size_t>(e + k)] = static_cast<int32_t>((k * 13 + 3) % n);
    }
    for (size_t i = 0; i < d.ea.size(); ++i) { d.ea[i] = 0.2F * static_cast<float>(std::cos(i * 0.23 - 0.3)); }
    const float denom = std::sqrt(static_cast<float>(dn + de));
    const float wScale = (denom == 0.0F) ? 0.15F : (0.15F / denom);
    for (size_t i = 0; i < d.we.size(); ++i) { d.we[i] = wScale * static_cast<float>(std::sin(i * 0.11 + 0.4)); }
    for (size_t i = 0; i < d.be.size(); ++i) { d.be[i] = 0.05F * static_cast<float>(std::cos(i * 0.31)); }
    for (size_t i = 0; i < d.wn.size(); ++i) { d.wn[i] = wScale * static_cast<float>(std::cos(i * 0.19 - 0.2)); }
    for (size_t i = 0; i < d.bn.size(); ++i) { d.bn[i] = 0.05F * static_cast<float>(std::sin(i * 0.29)); }
}

static void ComputeEdgeRef(MeshCaseData& d, std::vector<double>& agg,
                           int64_t n, int64_t e, int64_t dn, int64_t de, int64_t act)
{
    d.expEo.assign(static_cast<size_t>(e * de), 0.0F);
    agg.assign(static_cast<size_t>(n * de), 0.0);
    for (int64_t k = 0; k < e; ++k)
    {
        const int64_t src = d.ei[static_cast<size_t>(k)];
        const int64_t dst = d.ei[static_cast<size_t>(e + k)];
        for (int64_t j = 0; j < de; ++j)
        {
            double acc = d.be[static_cast<size_t>(j)];
            for (int64_t c = 0; c < dn; ++c)
            {
                acc += static_cast<double>(d.node[static_cast<size_t>(src * dn + c)]) *
                       d.we[static_cast<size_t>(c * de + j)];
                acc += static_cast<double>(d.node[static_cast<size_t>(dst * dn + c)]) *
                       d.we[static_cast<size_t>((dn + c) * de + j)];
            }
            for (int64_t c = 0; c < de; ++c)
            {
                acc += static_cast<double>(d.ea[static_cast<size_t>(k * de + c)]) *
                       d.we[static_cast<size_t>((2 * dn + c) * de + j)];
            }
            const double val = (act == 0) ? std::max(acc, 0.0) : std::tanh(acc);
            d.expEo[static_cast<size_t>(k * de + j)] = static_cast<float>(val);
            agg[static_cast<size_t>(dst * de + j)] += val;
        }
    }
}

static void ComputeNodeRef(MeshCaseData& d, const std::vector<double>& agg,
                           int64_t n, int64_t dn, int64_t de, int64_t act, bool residual)
{
    d.expNo.assign(static_cast<size_t>(n * dn), 0.0F);
    for (int64_t u = 0; u < n; ++u)
    {
        for (int64_t j = 0; j < dn; ++j)
        {
            double acc = d.bn[static_cast<size_t>(j)];
            for (int64_t c = 0; c < dn; ++c)
            {
                acc += static_cast<double>(d.node[static_cast<size_t>(u * dn + c)]) *
                       d.wn[static_cast<size_t>(c * dn + j)];
            }
            for (int64_t c = 0; c < de; ++c)
            {
                acc += agg[static_cast<size_t>(u * de + c)] * d.wn[static_cast<size_t>((dn + c) * dn + j)];
            }
            const double inc = (act == 0) ? std::max(acc, 0.0) : std::tanh(acc);
            const double base = residual ? static_cast<double>(d.node[static_cast<size_t>(u * dn + j)]) : 0.0;
            d.expNo[static_cast<size_t>(u * dn + j)] = static_cast<float>(base + inc);
        }
    }
}

static void RunCase(opp_smoke::Session& s, int64_t n, int64_t e, int64_t dn, int64_t de, int64_t act, bool residual,
                    double atol = 2e-3)
{
    MeshCaseData d{};
    InitCaseInputs(d, n, e, dn, de);
    std::vector<double> agg;
    ComputeEdgeRef(d, agg, n, e, dn, de, act);
    ComputeNodeRef(d, agg, n, dn, de, act, residual);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* tNode = s.Tensor<float>({n, dn}, d.node);
    auto* tEi = s.Tensor<int32_t>({2, e}, d.ei);
    auto* tEa = s.Tensor<float>({e, de}, d.ea);
    auto* tWe = s.Tensor<float>({2 * dn + de, de}, d.we);
    auto* tBe = s.Tensor<float>({de}, d.be);
    auto* tWn = s.Tensor<float>({dn + de, dn}, d.wn);
    auto* tBn = s.Tensor<float>({dn}, d.bn);
    auto* tNo = s.Tensor<float>({n, dn});
    auto* tEo = s.Tensor<float>({e, de});

    opp_smoke::Check(
        aclnnMeshEdgeMessagePassingGetWorkspaceSize(
            tNode, tEi, tEa, tWe, tBe, tWn, tBn, act, residual, tNo, tEo, &wsBytes, &executor),
        "aclnnMeshEdgeMessagePassingGetWorkspaceSize");
    s.Execute(aclnnMeshEdgeMessagePassing, wsBytes, executor);
    s.Expect<float>(tEo, d.expEo, atol);
    s.Expect<float>(tNo, d.expNo, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 8, 8, 16, 16, 0, true);
    RunCase(s, 24, 48, 16, 16, 0, true);
    RunCase(s, 16, 300, 16, 16, 1, false, 5e-3);
    RunCase(s, 32, 160, 32, 32, 0, true, 5e-3);
    RunCase(s, 128, 512, 64, 64, 0, true, 5e-3);
    RunCase(s, 130, 520, 64, 64, 1, true, 5e-3);
    RunCase(s, 480, 640, 64, 64, 0, true, 5e-3);
    RunCase(s, 600, 1024, 64, 64, 0, true, 5e-3);
    RunCase(s, 13, 19, 12, 8, 1, false);
}

int main()
{
    return opp_smoke::Run(Test);
}
