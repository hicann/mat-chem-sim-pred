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
#include <limits>
#include <vector>
#include "acl/acl.h"
#include "quant_scale_calib_host.h"

namespace {

bool QsUtCheckRoute(
    const std::vector<int64_t>& shape,
    int64_t mode,
    int64_t qmin,
    int64_t qmax,
    float pct,
    int32_t expectedRoute)
{
    int64_t cDim = shape.back();
    std::vector<int64_t> cShape = {cDim};
    qiji_qs_host::QsTensorDesc xDesc = {shape.data(), static_cast<int64_t>(shape.size()), ACL_FLOAT};
    qiji_qs_host::QsTensorDesc sDesc = {cShape.data(), 1, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc zDesc = {cShape.data(), 1, ACL_INT32};
    qiji_qs_host::QsTensorDesc qDesc = {shape.data(), static_cast<int64_t>(shape.size()), ACL_INT8};
    uint64_t wsBytes = 0;
    qiji_qs_host::QsDispatchTiling tiling = {};
    aclError rc = aclnnQuantScaleCalibGetWorkspaceSize(
        &xDesc, mode, qmin, qmax, pct, &sDesc, &zDesc, &qDesc, &wsBytes, &tiling);
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "route check failed with rc=%d\n", static_cast<int>(rc));
        return false;
    }
    if (wsBytes < sizeof(qiji_qs_host::QsDispatchTiling) || tiling.blockDim < 1) {
        return false;
    }
    if (expectedRoute >= 0 && tiling.routeId != expectedRoute) {
        std::fprintf(stderr, "expected route %d got %d\n", expectedRoute, tiling.routeId);
        return false;
    }
    return true;
}

bool QsUtExpectFail(
    const qiji_qs_host::QsTensorDesc* xDesc,
    int64_t mode,
    int64_t qmin,
    int64_t qmax,
    float pct,
    const qiji_qs_host::QsTensorDesc* sDesc,
    const qiji_qs_host::QsTensorDesc* zDesc,
    const qiji_qs_host::QsTensorDesc* qDesc)
{
    uint64_t ws = 0;
    qiji_qs_host::QsDispatchTiling tiling = {};
    aclError rc = aclnnQuantScaleCalibGetWorkspaceSize(
        xDesc, mode, qmin, qmax, pct, sDesc, zDesc, qDesc, &ws, &tiling);
    return rc != ACL_SUCCESS;
}

bool QsUtCheckValidationErrors()
{
    std::vector<int64_t> badShape = {0, 4};
    std::vector<int64_t> okShape = {8, 4};
    std::vector<int64_t> cShape = {4};
    std::vector<int64_t> ovfShape = {std::numeric_limits<int64_t>::max(), 2};
    qiji_qs_host::QsTensorDesc xBad = {badShape.data(), 2, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc xOk = {okShape.data(), 2, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc xOvf = {ovfShape.data(), 2, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc sDesc = {cShape.data(), 1, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc zDesc = {cShape.data(), 1, ACL_INT32};
    qiji_qs_host::QsTensorDesc qOk = {okShape.data(), 2, ACL_INT8};
    qiji_qs_host::QsTensorDesc qOvf = {ovfShape.data(), 2, ACL_INT8};
    qiji_qs_host::QsDispatchTiling tiling = {};

    bool ok = QsUtExpectFail(nullptr, 0, -128, 127, 99.99f, &sDesc, &zDesc, &qOk);
    ok = ok && QsUtExpectFail(&xBad, 0, -128, 127, 99.99f, &sDesc, &zDesc, &qOk);
    ok = ok && QsUtExpectFail(&xOvf, 0, -128, 127, 99.99f, &sDesc, &zDesc, &qOvf);
    ok = ok && QsUtExpectFail(&xOk, 4, -128, 127, 99.99f, &sDesc, &zDesc, &qOk);
    ok = ok && QsUtExpectFail(&xOk, 0, 10, 10, 99.99f, &sDesc, &zDesc, &qOk);
    ok = ok && QsUtExpectFail(&xOk, 2, -128, 127, 0.0f, &sDesc, &zDesc, &qOk);
    ok = ok && (aclnnQuantScaleCalib(nullptr, 0, &tiling, nullptr, nullptr, nullptr, nullptr, nullptr) != ACL_SUCCESS);
    return ok;
}

}

int main()
{
    bool ok = QsUtCheckValidationErrors();
    ok = ok && QsUtCheckRoute({16, 1}, 0, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_TINY_1CH);
    ok = ok && QsUtCheckRoute({64, 16}, 0, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_TINY_SYM);
    ok = ok && QsUtCheckRoute({16, 4}, 1, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_TINY_ASYM);
    ok = ok && QsUtCheckRoute({256, 8}, 2, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_PCT_TOP2);
    ok = ok && QsUtCheckRoute({64, 4096}, 0, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_WIDE_128);
    ok = ok && QsUtCheckRoute({128, 16}, 3, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_TINY_SYM);
    ok = ok && QsUtCheckRoute({17, 13}, 0, -128, 127, 99.99f, qiji_qs_host::QS_ROUTE_FALLBACK);
    std::printf("ut_quant_scale_calib: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
