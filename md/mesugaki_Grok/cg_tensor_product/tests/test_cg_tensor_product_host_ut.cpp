/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>

#include "acl/acl.h"
#include "cg_tensor_product_host.h"

namespace {

struct CgtpTestInvalidCase {
    const char* label;
    void* a;
    void* b;
    void* w;
    void* path;
    void* out;
    int64_t rows;
    int64_t numPaths;
    int64_t l1;
    int64_t l2;
    int64_t wm;
    int64_t outWidth;
    int64_t cores;
    void* stream;
};

int CgtpTestExpectInvalid(const CgtpTestInvalidCase& tc)
{
    const int32_t rc = aclnnCgTensorProduct(
        tc.a, tc.b, tc.w, tc.path, tc.out,
        tc.rows, tc.numPaths, tc.l1, tc.l2, tc.wm, tc.outWidth, tc.cores, tc.stream);
    if (rc != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[CGTP UT] FAIL " << tc.label << ": got=" << rc << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int cgtpSentinel = 0;
    void* p = &cgtpSentinel;
    const CgtpTestInvalidCase cases[] = {
        {"null_stream", p, p, p, p, p, 4, 1, 1, 1, 3, 3, 20, nullptr},
        {"cores_zero", p, p, p, p, p, 4, 1, 1, 1, 3, 3, 0, p},
        {"null_a", nullptr, p, p, p, p, 4, 1, 1, 1, 3, 3, 20, p},
        {"null_b", p, nullptr, p, p, p, 4, 1, 1, 1, 3, 3, 20, p},
        {"null_w", p, p, nullptr, p, p, 4, 1, 1, 1, 3, 3, 20, p},
        {"null_path", p, p, p, nullptr, p, 4, 1, 1, 1, 3, 3, 20, p},
        {"null_out", p, p, p, p, nullptr, 4, 1, 1, 1, 3, 3, 20, p},
        {"rows_neg", p, p, p, p, p, -1, 1, 1, 1, 3, 3, 20, p},
        {"paths_neg", p, p, p, p, p, 4, -1, 1, 1, 3, 0, 20, p},
        {"paths_hi", p, p, p, p, p, 4, 129, 1, 1, 3, 3, 20, p},
        {"l1_hi", p, p, p, p, p, 4, 1, 4, 1, 3, 3, 20, p},
        {"l2_neg", p, p, p, p, p, 4, 1, 1, -1, 3, 3, 20, p},
        {"wm_even", p, p, p, p, p, 4, 1, 1, 1, 2, 3, 20, p},
        {"empty_width_nz", p, p, p, p, p, 4, 0, 1, 1, 3, 3, 20, p},
        {"nonempty_width_z", p, p, p, p, p, 4, 1, 1, 1, 3, 0, 20, p},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        failures += CgtpTestExpectInvalid(tc);
    }
    if (failures != 0) {
        return 1;
    }
    std::cout << "cg_tensor_product host UT passed." << std::endl;
    return 0;
}
