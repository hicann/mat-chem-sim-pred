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

#include "acl/acl.h"
#include "sgemm_fp16_cube_host.h"

namespace {

struct SgemmTestInvalidCase {
    const char* label;
    bool nullA;
    bool nullB;
    bool nullC;
    bool nullStream;
    int64_t batch;
    int64_t m;
    int64_t n;
    int64_t k;
    int64_t scaleA;
    int64_t scaleB;
    int64_t cores;
};

int SgemmTestVerifyCase(const SgemmTestInvalidCase& tc, void* validPtr)
{
    const int32_t got = aclnnSgemmFp16Cube(
        tc.nullA ? nullptr : validPtr,
        tc.nullB ? nullptr : validPtr,
        tc.nullC ? nullptr : validPtr,
        tc.batch, tc.m, tc.n, tc.k, tc.scaleA, tc.scaleB, false, false, tc.cores,
        tc.nullStream ? nullptr : validPtr);
    if (got != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[sgemm_fp16_cube_ut] " << tc.label << " got=" << got << "\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int sentinel = 0;
    void* validPtr = &sentinel;
    const SgemmTestInvalidCase cases[] = {
        {"case_1", true, false, false, false, 1, 64, 64, 64, 11, 11, 20},
        {"case_2", false, true, false, false, 1, 64, 64, 64, 11, 11, 20},
        {"case_3", false, false, true, false, 1, 64, 64, 64, 11, 11, 20},
        {"case_4", false, false, false, true, 1, 64, 64, 64, 11, 11, 20},
        {"case_5", false, false, false, false, 0, 64, 64, 64, 11, 11, 20},
        {"case_6", false, false, false, false, 33, 64, 64, 64, 11, 11, 20},
        {"case_7", false, false, false, false, 1, 4097, 64, 64, 11, 11, 20},
        {"case_8", false, false, false, false, 1, 64, 64, 64, -1, 11, 20},
        {"case_9", false, false, false, false, 1, 64, 64, 64, 11, 12, 20},
        {"case_10", false, false, false, false, 1, 64, 64, 64, 11, 11, 0},
        {"case_11", false, false, false, false, 32, 4096, 4096, 4096, 11, 11, 20},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        failures += SgemmTestVerifyCase(tc, validPtr);
    }
    if (failures != 0) {
        return 1;
    }
    std::cout << "sgemm_fp16_cube host UT passed.\n";
    return 0;
}
