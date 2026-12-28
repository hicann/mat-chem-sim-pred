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
#include <limits>

#include "acl/acl.h"
#include "radial_basis_batch_host.h"

namespace {

struct RbbInvalidCase {
    const char* tag;
    void* d;
    void* idx;
    void* rbf;
    int64_t batch;
    int64_t atoms;
    int64_t neigh;
    aclDataType dtype;
    float rC;
    float rMin;
    int64_t numBasis;
    int64_t pOrder;
    void* stream;
};

int RunRbbInvalidCase(const RbbInvalidCase& tc)
{
    const int32_t ret = aclnnRadialBasisBatch(
        tc.d, tc.idx, tc.rbf, tc.batch, tc.atoms, tc.neigh,
        tc.dtype, tc.rC, tc.rMin, tc.numBasis, tc.pOrder, 20, tc.stream);
    if (ret == ACL_ERROR_INVALID_PARAM) {
        return 0;
    }
    std::cerr << "[RBB UT] unexpected status for " << tc.tag << ": " << ret << "\n";
    return 1;
}

}  // namespace

int main()
{
    int sentinel = 0;
    void* validPtr = &sentinel;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const RbbInvalidCase cases[] = {
        {"null_d",      nullptr,  validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 8,  5, validPtr},
        {"null_idx",    validPtr, nullptr,  validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 8,  5, validPtr},
        {"null_rbf",    validPtr, validPtr, nullptr,  1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 8,  5, validPtr},
        {"null_stream", validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 8,  5, nullptr},
        {"bad_dtype",   validPtr, validPtr, validPtr, 1,       4,    4,   ACL_INT32, 5.0f, 0.5f, 8,  5, validPtr},
        {"rc_lo",       validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 2.5f, 0.5f, 8,  5, validPtr},
        {"rmin_lo",     validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.1f, 8,  5, validPtr},
        {"nb_zero",     validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 0,  5, validPtr},
        {"nb_hi",       validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 17, 5, validPtr},
        {"p_bad",       validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, 5.0f, 0.5f, 8,  3, validPtr},
        {"k_hi",        validPtr, validPtr, validPtr, 1,       4,    129, ACL_FLOAT, 5.0f, 0.5f, 8,  5, validPtr},
        {"rc_nan",      validPtr, validPtr, validPtr, 1,       4,    4,   ACL_FLOAT, qnan, 0.5f, 8,  5, validPtr},
        {"overflow",    validPtr, validPtr, validPtr, 1000000, 1000, 64,  ACL_FLOAT, 5.0f, 0.5f, 8,  5, validPtr},
    };
    int errCount = 0;
    for (const auto& tc : cases) {
        errCount += RunRbbInvalidCase(tc);
    }
    if (errCount != 0) {
        return 1;
    }
    std::cout << "radial_basis_batch host UT passed.\n";
    return 0;
}
