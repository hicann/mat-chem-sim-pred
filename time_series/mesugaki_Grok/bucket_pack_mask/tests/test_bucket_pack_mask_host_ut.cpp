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
#include "bucket_pack_mask_host.h"

namespace {

int BpmTestExpectInvalid(int32_t actualStatus, const char* caseTag)
{
    if (actualStatus != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "BPM_UT FAIL [" << caseTag << "] got=" << actualStatus << std::endl;
        return 1;
    }
    return 0;
}

int BpmTestNullPointers(void* validPtr, const int64_t* okBnd)
{
    int errs = 0;
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(nullptr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_seqs");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, nullptr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_off");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, nullptr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_packed");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, nullptr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_mask");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, nullptr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_inv");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, nullptr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "null_caps");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 20, nullptr), "null_stream");
    return errs;
}

int BpmTestInvalidAttrs(void* validPtr, const int64_t* okBnd, const int64_t* badBnd)
{
    int errs = 0;
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, nullptr, 2, 0.0f, 20, validPtr), "null_bnd");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 0, 0.0f, 20, validPtr), "k_zero");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, badBnd, 2, 0.0f, 20, validPtr), "unsorted_bnd");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 257, 1, 5, false, okBnd, 2, 0.0f, 20, validPtr), "c_hi");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 17, 5, false, okBnd, 2, 0.0f, 20, validPtr), "g_hi");
    errs += BpmTestExpectInvalid(
        aclnnBucketPackMask(validPtr, validPtr, validPtr, validPtr, validPtr, validPtr,
                            2, 5, 4, 1, 5, false, okBnd, 2, 0.0f, 0, validPtr), "cores_zero");
    return errs;
}

}  // namespace

int main()
{
    int bpmSentinel = 0;
    void* validPtr = &bpmSentinel;
    const int64_t okBounds[2] = {4, 16};
    const int64_t badBounds[2] = {16, 4};

    const int totalFails = BpmTestNullPointers(validPtr, okBounds) +
                           BpmTestInvalidAttrs(validPtr, okBounds, badBounds);
    if (totalFails != 0) {
        return 1;
    }
    std::cout << "bucket_pack_mask host UT passed." << std::endl;
    return 0;
}
