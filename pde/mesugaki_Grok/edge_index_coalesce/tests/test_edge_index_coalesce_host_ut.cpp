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
#include "edge_index_coalesce_host.h"

namespace {

int EicTestAssertStatus(int32_t gotRc, int32_t wantRc, const char* tag)
{
    if (gotRc != wantRc) {
        std::cerr << "[EicHostUT] FAIL " << tag << ": got=" << gotRc << " want=" << wantRc << "\n";
        return 1;
    }
    return 0;
}

int EicTestPtrChecks(void* tok)
{
    int errs = 0;
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 1, 4, 20, tok),
        ACL_SUCCESS, "empty_k0");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(nullptr, tok, tok, tok, tok, tok, tok, 3, 2, 1, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "null_src");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, nullptr, tok, tok, tok, tok, 3, 2, 1, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "null_attr");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, nullptr, tok, 3, 2, 1, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "null_out_attr");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 2, 1, 4, 20, nullptr),
        ACL_ERROR_INVALID_PARAM, "null_stream");
    return errs;
}

int EicTestRangeChecks(void* tok)
{
    int errs = 0;
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, -1, 0, 1, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "neg_k");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 4, 1, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "u_gt_k");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 2, 257, 4, 20, tok),
        ACL_ERROR_INVALID_PARAM, "d_gt_256");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 2, 1, 0, 20, tok),
        ACL_ERROR_INVALID_PARAM, "nodes_0");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 2, 1, 1048577, 20, tok),
        ACL_ERROR_INVALID_PARAM, "nodes_gt_max");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 3, 2, 1, 4, 0, tok),
        ACL_ERROR_INVALID_PARAM, "cores_0");
    errs += EicTestAssertStatus(
        aclnnEdgeIndexCoalesce(tok, tok, tok, tok, tok, tok, tok, 4194304, 0, 256, 1024, 20, tok),
        ACL_ERROR_INVALID_PARAM, "kd_overflow");
    return errs;
}

}  // namespace

int main()
{
    int32_t anchor = 0;
    void* stubPtr = &anchor;
    const int totalFails = EicTestPtrChecks(stubPtr) + EicTestRangeChecks(stubPtr);
    if (totalFails != 0) {
        return 1;
    }
    std::cout << "edge_index_coalesce host UT passed.\n";
    return 0;
}
