/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_host.h"

namespace qiji_nl_host {

NlPbcOpMeta GetNlPbcOpMeta() {
    NlPbcOpMeta meta;
    meta.op_type = "NeighborListPbcFixedK";
    meta.num_inputs = 2;
    meta.num_outputs = 3;
    meta.num_attrs = 2;
    return meta;
}

bool ValidateNlPbcDims(const NlPbcTensorDims& dims) {
    if (dims.num_batches <= 0 || dims.num_atoms <= 0) {
        return false;
    }
    if (dims.top_k <= 0 || dims.top_k > 128) {
        return false;
    }
    return dims.r_cut > 0.0f;
}

bool ComputeNlPbcBufferBytes(
    const NlPbcTensorDims& dims,
    uint64_t& pos_bytes,
    uint64_t& box_bytes,
    uint64_t& idx_bytes,
    uint64_t& dist_bytes,
    uint64_t& num_bytes) {
    if (!ValidateNlPbcDims(dims)) {
        return false;
    }
    uint64_t b = static_cast<uint64_t>(dims.num_batches);
    uint64_t n = static_cast<uint64_t>(dims.num_atoms);
    uint64_t k = static_cast<uint64_t>(dims.top_k);
    uint64_t bn = 0;
    uint64_t bn3 = 0;
    uint64_t b9 = 0;
    uint64_t bnk = 0;
    if (!SafeMulU64(b, n, bn)) {
        return false;
    }
    if (!SafeMulU64(bn, 3ULL, bn3)) {
        return false;
    }
    if (!SafeMulU64(b, 9ULL, b9)) {
        return false;
    }
    if (!SafeMulU64(bn, k, bnk)) {
        return false;
    }
    bool ok_pos = SafeMulU64(bn3, sizeof(float), pos_bytes);
    bool ok_box = SafeMulU64(b9, sizeof(float), box_bytes);
    bool ok_idx = SafeMulU64(bnk, sizeof(int32_t), idx_bytes);
    bool ok_dist = SafeMulU64(bnk, sizeof(float), dist_bytes);
    bool ok_num = SafeMulU64(bn, sizeof(int32_t), num_bytes);
    return ok_pos && ok_box && ok_idx && ok_dist && ok_num;
}

}
