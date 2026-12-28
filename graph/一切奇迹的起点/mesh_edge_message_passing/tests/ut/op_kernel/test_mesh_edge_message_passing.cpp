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
#include <cstdio>
#include <vector>
#include "mesh_edge_message_passing_tiling.h"

namespace {

float ApplyActHost(float val, int32_t actMode)
{
    if (actMode == 0) {
        return (val > 0.0F) ? val : 0.0F;
    }
    return std::tanh(val);
}

void RunHostMeshMp(
    const std::vector<float>& node, const std::vector<int32_t>& edgeIndex, const std::vector<float>& edgeAttr,
    const std::vector<float>& we, const std::vector<float>& be,
    const std::vector<float>& wn, const std::vector<float>& bn,
    int32_t n, int32_t e, int32_t dn, int32_t de, int32_t actMode, bool useRes,
    std::vector<float>& nodeOut, std::vector<float>& edgeOut)
{
    edgeOut.assign(static_cast<size_t>(e * de), 0.0F);
    std::vector<float> agg(static_cast<size_t>(n * de), 0.0F);
    for (int32_t k = 0; k < e; ++k) {
        int32_t s = edgeIndex[static_cast<size_t>(k)];
        int32_t d = edgeIndex[static_cast<size_t>(e + k)];
        for (int32_t o = 0; o < de; ++o) {
            float acc = be[static_cast<size_t>(o)];
            for (int32_t i = 0; i < dn; ++i) {
                acc += node[static_cast<size_t>(s * dn + i)] * we[static_cast<size_t>(i * de + o)];
                acc += node[static_cast<size_t>(d * dn + i)] * we[static_cast<size_t>((dn + i) * de + o)];
            }
            for (int32_t i = 0; i < de; ++i) {
                acc += edgeAttr[static_cast<size_t>(k * de + i)] * we[static_cast<size_t>((2 * dn + i) * de + o)];
            }
            float val = ApplyActHost(acc, actMode);
            edgeOut[static_cast<size_t>(k * de + o)] = val;
            agg[static_cast<size_t>(d * de + o)] += val;
        }
    }
    nodeOut.assign(static_cast<size_t>(n * dn), 0.0F);
    for (int32_t v = 0; v < n; ++v) {
        for (int32_t o = 0; o < dn; ++o) {
            float acc = bn[static_cast<size_t>(o)];
            for (int32_t i = 0; i < dn; ++i) {
                acc += node[static_cast<size_t>(v * dn + i)] * wn[static_cast<size_t>(i * dn + o)];
            }
            for (int32_t i = 0; i < de; ++i) {
                acc += agg[static_cast<size_t>(v * de + i)] * wn[static_cast<size_t>((dn + i) * dn + o)];
            }
            float inc = ApplyActHost(acc, actMode);
            nodeOut[static_cast<size_t>(v * dn + o)] = useRes ? (node[static_cast<size_t>(v * dn + o)] + inc) : inc;
        }
    }
}

bool VerifyRoutingPlan()
{
    struct RouteCase {
        int32_t n;
        int32_t e;
        int32_t dn;
        int32_t de;
        int32_t expPath;
        int32_t expSub;
    };
    const RouteCase kCases[] = {
        {256, 1024, 64, 64, me_mp_plan::kRouteCubeStream, me_mp_plan::kCubeCompact64},
        {1024, 4096, 64, 64, me_mp_plan::kRouteCubeStream, me_mp_plan::kCubeLarge64},
        {2, 10000, 32, 32, me_mp_plan::kRouteCubeStream, me_mp_plan::kCubeLowNode32},
        {64, 256, 64, 64, me_mp_plan::kRouteUbGraph, me_mp_plan::kUbWide64},
        {32, 2048, 16, 16, me_mp_plan::kRouteUbGraph, me_mp_plan::kUbHighEdge},
        {8, 8, 16, 16, me_mp_plan::kRouteUbGraph, me_mp_plan::kUbFastSmall},
        {64, 256, 36, 20, me_mp_plan::kRouteUbGraph, me_mp_plan::kUbGenSmall},
        {2, 1, 2, 1, me_mp_plan::kRouteUbGraph, me_mp_plan::kUbGenSmall},
    };
    MeshEdgeMpTiling cfg{};
    for (const auto& c : kCases) {
        if (!me_mp_plan::PlanMeshEdgeMpTiling(c.n, c.e, c.dn, c.de, 0, true, 20, cfg)) {
            return false;
        }
        if (cfg.routePath != c.expPath || cfg.subMode != c.expSub) {
            return false;
        }
    }
    return !me_mp_plan::PlanMeshEdgeMpTiling(0, 1, 2, 1, 0, true, 20, cfg);
}

bool VerifyHandCase()
{
    std::vector<float> nodeOut;
    std::vector<float> edgeOut;
    RunHostMeshMp(
        {1.0F, 0.0F, 0.0F, 2.0F}, {0, 1}, {0.5F},
        {1.0F, 1.0F, 1.0F, 1.0F, 1.0F}, {0.0F},
        {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F}, {0.0F, 0.0F},
        2, 1, 2, 1, 0, true, nodeOut, edgeOut);
    const std::vector<float> expNode = {2.0F, 1.0F, 5.5F, 7.5F};
    if (std::fabs(edgeOut[0] - 3.5F) > 1e-5F) {
        return false;
    }
    for (size_t i = 0; i < expNode.size(); ++i) {
        if (std::fabs(nodeOut[i] - expNode[i]) > 1e-5F) {
            return false;
        }
    }
    return true;
}

}

int main()
{
    if (!VerifyRoutingPlan() || !VerifyHandCase()) {
        std::fprintf(stderr, "FAIL: mesh_edge_message_passing UT\n");
        return 1;
    }
    std::puts("PASS: mesh_edge_message_passing UT");
    return 0;
}
