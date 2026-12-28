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
#include <iostream>
#include <limits>

#include "acl/acl.h"
#include "neighbor_list_pbc_fixed_k_host.h"

namespace {

int NlpUtExpectInvalidParam(int32_t retCode, const char* caseTag)
{
    if (retCode != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[nlp_host_ut] FAIL " << caseTag << ": ret=" << retCode << std::endl;
        return 1;
    }
    return 0;
}

int NlpUtTestNullArgs(void* ptr)
{
    int errs = 0;
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(nullptr, ptr, ptr, ptr, ptr, 1, 2, 4, 5.0f, 20, ptr), "null_pos");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, nullptr, ptr, ptr, ptr, 1, 2, 4, 5.0f, 20, ptr), "null_box");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, nullptr, ptr, ptr, 1, 2, 4, 5.0f, 20, ptr), "null_idx");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, nullptr, ptr, 1, 2, 4, 5.0f, 20, ptr), "null_dist");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, nullptr, 1, 2, 4, 5.0f, 20, ptr), "null_num");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 4, 5.0f, 20, nullptr), "null_stream");
    return errs;
}

int NlpUtTestShapeAndAttrBounds(void* ptr)
{
    int errs = 0;
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 0, 2, 4, 5.0f, 20, ptr), "b_zero");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 4097, 2, 4, 5.0f, 20, ptr), "b_hi");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 0, 4, 5.0f, 20, ptr), "n_zero");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 100001, 4, 5.0f, 20, ptr), "n_hi");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 0, 5.0f, 20, ptr), "k_zero");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 129, 5.0f, 20, ptr), "k_hi");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 4, 0.0f, 20, ptr), "rcut_zero");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 4, qnan, 20, ptr), "rcut_nan");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1, 2, 4, 5.0f, 0, ptr), "cores_zero");
    errs += NlpUtExpectInvalidParam(aclnnNeighborListPbcFixedK(ptr, ptr, ptr, ptr, ptr, 1000, 100000, 64, 5.0f, 20, ptr), "bnk_overflow");
    return errs;
}

}  // namespace

int main()
{
    int sentinel = 0;
    void* ptr = &sentinel;
    const int errs = NlpUtTestNullArgs(ptr) + NlpUtTestShapeAndAttrBounds(ptr);
    if (errs != 0) {
        return 1;
    }
    std::cout << "neighbor_list_pbc_fixed_k host UT passed." << std::endl;
    return 0;
}
