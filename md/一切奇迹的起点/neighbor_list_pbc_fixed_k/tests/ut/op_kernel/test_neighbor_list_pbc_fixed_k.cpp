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
#include "neighbor_list_pbc_fixed_k_host.h"

namespace qiji_nl_ut {

static bool TestOpMetaAndValidation() {
    qiji_nl_host::NlPbcOpMeta meta = qiji_nl_host::GetNlPbcOpMeta();
    if (meta.num_inputs != 2 || meta.num_outputs != 3 || meta.num_attrs != 2) {
        return false;
    }
    qiji_nl_host::NlPbcTensorDims bad_k{1, 10, 0, 3.0f};
    if (qiji_nl_host::ValidateNlPbcDims(bad_k)) {
        return false;
    }
    qiji_nl_host::NlPbcTensorDims bad_r{1, 10, 8, 0.0f};
    if (qiji_nl_host::ValidateNlPbcDims(bad_r)) {
        return false;
    }
    qiji_nl_host::NlPbcTensorDims ok{2, 10, 8, 3.0f};
    uint64_t pb = 0;
    uint64_t bb = 0;
    uint64_t ib = 0;
    uint64_t db = 0;
    uint64_t nb = 0;
    if (!qiji_nl_host::ComputeNlPbcBufferBytes(ok, pb, bb, ib, db, nb)) {
        return false;
    }
    return (pb == 240u) && (bb == 72u) && (ib == 640u) && (db == 640u) && (nb == 80u);
}

static bool TestSmallRegimes() {
    qiji_nl_host::NlPbcTilingParam t;
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 1, 8, 5.0f, 20, t) || t.regime != 0u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(4, 1, 8, 5.0f, 20, t) || t.regime != 1u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 8, 64, 5.0f, 20, t) || t.regime != 2u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 9, 8, 2.8f, 20, t) || t.regime != 3u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(2, 10, 8, 3.0f, 20, t) || t.regime != 4u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(64, 10, 8, 3.0f, 20, t) || t.regime != 5u) {
        return false;
    }
    return true;
}

static bool TestLargeRegimes() {
    qiji_nl_host::NlPbcTilingParam t;
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 101, 64, 5.0f, 20, t) || t.regime != 6u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(8, 103, 64, 5.0f, 20, t) || t.regime != 7u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 512, 32, 5.0f, 20, t) || t.regime != 8u) {
        return false;
    }
    if (!qiji_nl_host::ComputeNlPbcTiling(1, 100000, 64, 5.0f, 20, t)) {
        return false;
    }
    return (t.regime == 9u) && (t.workspace_bytes > 0u) && (t.grid_chunks >= 1);
}

static bool TestNullBufferRejection() {
    qiji_nl_host::NlPbcTensorDims dims{1, 4, 4, 3.0f};
    aclError err = qiji_nl_host::RunNeighborListPbcFixedKHost(
        nullptr, nullptr, nullptr, nullptr, nullptr, dims, 20, nullptr);
    return err == ACL_ERROR_INVALID_PARAM;
}

}

int main() {
    bool ok = qiji_nl_ut::TestOpMetaAndValidation() &&
        qiji_nl_ut::TestSmallRegimes() &&
        qiji_nl_ut::TestLargeRegimes() &&
        qiji_nl_ut::TestNullBufferRejection();
    std::cout << (ok ? "UT PASS" : "UT FAIL") << std::endl;
    return ok ? 0 : 1;
}
