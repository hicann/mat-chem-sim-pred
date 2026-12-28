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
#include "body_slice_extract_host.h"

namespace {

int BseTestExpectInvalid(int32_t actualStatus, const char* caseTag)
{
    if (actualStatus != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[BseHostUT] FAIL " << caseTag << " status=" << actualStatus << "\n";
        return 1;
    }
    return 0;
}

int BseTestNullPtrCases(void* validPtr)
{
    int errors = 0;
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(nullptr, validPtr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "null_x");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, nullptr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "null_starts");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, nullptr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "null_steps");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, nullptr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "null_y");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, nullptr), "null_stream");
    return errors;
}

int BseTestBoundAndModeCases(void* validPtr)
{
    int errors = 0;
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 0, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "batch_0");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 9, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "batch_9");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 513, 4, 4, false, "crop", 0.0f, 20, validPtr), "s0_513");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "wrap", 0.0f, 20, validPtr), "bad_mode");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 1, 10, 10, 10, 4, 4, 4, false, "crop", 0.0f, 0, validPtr), "zero_cores");
    errors += BseTestExpectInvalid(
        aclnnBodySliceExtract(validPtr, validPtr, validPtr, validPtr, validPtr, 8, 1024, 1024, 1024, 4, 4, 4, false, "crop", 0.0f, 20, validPtr), "vol_overflow");
    return errors;
}

}  // namespace

int main()
{
    int32_t sentinel = 0;
    void* devStub = &sentinel;
    const int failCount = BseTestNullPtrCases(devStub) + BseTestBoundAndModeCases(devStub);
    if (failCount != 0) {
        return 1;
    }
    std::cout << "body_slice_extract host UT passed.\n";
    return 0;
}
