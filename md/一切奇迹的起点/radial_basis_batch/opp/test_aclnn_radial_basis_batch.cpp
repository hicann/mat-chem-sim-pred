/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_radial_basis_batch.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

#include <cmath>
#include <cstdint>
#include <vector>

namespace qiji_rb_smoke {

static std::vector<float> ComputeRefRadialBasis(
    const std::vector<float>& dVals,
    const std::vector<int32_t>& idxVals,
    double rCut,
    double rMin,
    int64_t nb,
    int64_t order)
{
    constexpr double kPi = 3.14159265358979323846;
    const double span = rCut - rMin;
    if (rCut == 0.0 || span <= 0.0) {
        return {};
    }
    const double norm = std::sqrt(2.0 / span);
    std::vector<float> out(dVals.size() * static_cast<size_t>(nb), 0.0f);
    for (size_t e = 0U; e < dVals.size(); ++e) {
        if (idxVals[e] == -1) {
            continue;
        }
        const double dVal = static_cast<double>(dVals[e]);
        const double r = (dVal < rMin) ? rMin : dVal;
        if (r >= rCut || rCut == 0.0) {
            continue;
        }
        const double ratio = (rCut == 0.0) ? 0.0 : (r / rCut);
        const double env = std::pow(1.0 - ratio, static_cast<double>(order));
        const double diff = r - rMin;
        for (int64_t c = 0; c < nb; ++c) {
            const double n = static_cast<double>(c + 1);
            const double phi = (diff > 0.0)
                ? (norm * std::sin(n * kPi * diff / span) / diff)
                : (norm * n * kPi / span);
            out[e * static_cast<size_t>(nb) + static_cast<size_t>(c)] = static_cast<float>(phi * env);
        }
    }
    return out;
}

static void RunSmokeCase(
    opp_smoke::Session& session,
    const std::vector<int64_t>& inShape,
    const std::vector<float>& dVals,
    const std::vector<int32_t>& idxVals,
    double rCut,
    double rMin,
    int64_t nb,
    int64_t order)
{
    std::vector<int64_t> outShape = inShape;
    outShape.push_back(nb);
    aclTensor* dTensor = session.Tensor<float>(inShape, dVals);
    aclTensor* idxTensor = session.Tensor<int32_t>(inShape, idxVals);
    aclTensor* rbfTensor = session.Tensor<float>(outShape);

    uint64_t workspaceSize = 0ULL;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnRadialBasisBatchGetWorkspaceSize(
            dTensor, idxTensor, rCut, rMin, nb, order, rbfTensor, &workspaceSize, &executor),
        "aclnnRadialBasisBatchGetWorkspaceSize");
    session.Execute(aclnnRadialBasisBatch, workspaceSize, executor);

    const std::vector<float> expected = ComputeRefRadialBasis(dVals, idxVals, rCut, rMin, nb, order);
    session.Expect<float>(rbfTensor, expected, 1.0e-4);
}

static void RunSmokeSuite(opp_smoke::Session& session)
{
    const std::vector<float> dEdgeCases = {
        0.5f, 0.05f, 1.25f, 2.75f,
        4.25f, 5.0f, 6.5f, 2.0f
    };
    const std::vector<int32_t> idxEdgeCases = {
        0, 1, 2, 3,
        1, 2, 0, -1
    };
    RunSmokeCase(session, {1, 2, 4}, dEdgeCases, idxEdgeCases, 5.0, 0.5, 8, 5);
    RunSmokeCase(session, {1, 2, 4}, dEdgeCases, idxEdgeCases, 5.0, 0.5, 13, 4);
}

}

int main()
{
    return opp_smoke::Run(qiji_rb_smoke::RunSmokeSuite);
}
