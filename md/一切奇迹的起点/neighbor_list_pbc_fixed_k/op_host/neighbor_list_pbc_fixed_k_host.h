/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_HOST_H
#define QIJI_NL_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "neighbor_list_pbc_fixed_k_tiling.h"

namespace qiji_nl_host {

struct NlPbcTensorDims {
    int64_t num_batches;
    int64_t num_atoms;
    int64_t top_k;
    float r_cut;
};

struct NlPbcOpMeta {
    const char* op_type;
    int32_t num_inputs;
    int32_t num_outputs;
    int32_t num_attrs;
};

NlPbcOpMeta GetNlPbcOpMeta();

bool ValidateNlPbcDims(const NlPbcTensorDims& dims);

bool ComputeNlPbcBufferBytes(
    const NlPbcTensorDims& dims,
    uint64_t& pos_bytes,
    uint64_t& box_bytes,
    uint64_t& idx_bytes,
    uint64_t& dist_bytes,
    uint64_t& num_bytes);

aclError RunNeighborListPbcFixedKHost(
    void* pos_dev,
    void* box_dev,
    void* idx_dev,
    void* dist_dev,
    void* num_dev,
    const NlPbcTensorDims& dims,
    int64_t core_count,
    aclrtStream stream);

}

extern "C" {

aclError aclnnNeighborListPbcFixedK(
    void* pos_dev,
    void* box_dev,
    void* idx_dev,
    void* dist_dev,
    void* num_dev,
    int64_t num_batches,
    int64_t num_atoms,
    int64_t top_k,
    float r_cut,
    aclrtStream stream);

}

#endif
