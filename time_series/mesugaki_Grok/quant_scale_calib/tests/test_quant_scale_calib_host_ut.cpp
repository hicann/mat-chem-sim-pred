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
#include <iostream>
#include <limits>

#include "acl/acl.h"
#include "quant_scale_calib_host.h"

namespace {

struct QscTestInvalidSpec {
    const char* tag;
    uint32_t nullMask;
    int64_t rows;
    int64_t cols;
    int64_t mode;
    int64_t qmin;
    int64_t qmax;
    float pct;
    int64_t cores;
};

int QscTestVerifyInvalid(const QscTestInvalidSpec& spec, void* validPtr)
{
    void* px = ((spec.nullMask & 1U) != 0U) ? nullptr : validPtr;
    void* ps = ((spec.nullMask & 2U) != 0U) ? nullptr : validPtr;
    void* pz = ((spec.nullMask & 4U) != 0U) ? nullptr : validPtr;
    void* pq = ((spec.nullMask & 8U) != 0U) ? nullptr : validPtr;
    void* st = ((spec.nullMask & 16U) != 0U) ? nullptr : validPtr;
    const int32_t got = aclnnQuantScaleCalib(
        px, ps, pz, pq, spec.rows, spec.cols, spec.mode, spec.qmin, spec.qmax, spec.pct, spec.cores, st);
    if (got != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "QscTest FAIL " << spec.tag << ": got=" << got << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int qscSentinel = 0;
    void* validPtr = &qscSentinel;
    const float qNan = std::numeric_limits<float>::quiet_NaN();
    const QscTestInvalidSpec cases[] = {
        {"null_x", 1U, 16, 8, 0, -128, 127, 99.99f, 20},
        {"null_scale", 2U, 16, 8, 0, -128, 127, 99.99f, 20},
        {"null_zp", 4U, 16, 8, 0, -128, 127, 99.99f, 20},
        {"null_q", 8U, 16, 8, 0, -128, 127, 99.99f, 20},
        {"null_stream", 16U, 16, 8, 0, -128, 127, 99.99f, 20},
        {"rows_zero", 0U, 0, 8, 0, -128, 127, 99.99f, 20},
        {"c_zero", 0U, 16, 0, 0, -128, 127, 99.99f, 20},
        {"c_hi", 0U, 16, 8193, 0, -128, 127, 99.99f, 20},
        {"bad_mode", 0U, 16, 8, 4, -128, 127, 99.99f, 20},
        {"qmin_lo", 0U, 16, 8, 0, -129, 127, 99.99f, 20},
        {"qmax_hi", 0U, 16, 8, 0, -128, 128, 99.99f, 20},
        {"qmax_zero", 0U, 16, 8, 0, -8, 0, 99.99f, 20},
        {"qmin_ge_qmax", 0U, 16, 8, 0, 10, 10, 99.99f, 20},
        {"pct_lo", 0U, 16, 8, 2, -128, 127, 49.9f, 20},
        {"pct_hi", 0U, 16, 8, 2, -128, 127, 100.0f, 20},
        {"pct_nan", 0U, 16, 8, 2, -128, 127, qNan, 20},
        {"cores_zero", 0U, 16, 8, 0, -128, 127, 99.99f, 0},
        {"overflow", 0U, 1LL << 20, 128, 0, -128, 127, 99.99f, 20},
    };
    int errCnt = 0;
    for (const auto& item : cases) {
        errCnt += QscTestVerifyInvalid(item, validPtr);
    }
    if (errCnt != 0) {
        return 1;
    }
    std::cout << "quant_scale_calib host UT passed." << std::endl;
    return 0;
}
