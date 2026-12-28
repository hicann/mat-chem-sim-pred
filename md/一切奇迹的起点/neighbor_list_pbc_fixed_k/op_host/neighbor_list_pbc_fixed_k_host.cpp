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

extern "C" uint32_t aclrtlaunch_neighbor_list_pbc_fixed_k_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void* pos,
    void* box,
    void* idx,
    void* dist,
    void* num,
    void* workspace,
    int64_t num_batches,
    int64_t num_atoms,
    int64_t top_k,
    float r_cut,
    int32_t grid_chunks,
    uint32_t regime);

namespace qiji_nl_host {

static int64_t QueryNlAicCoreCount() {
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS) {
        return 20;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_AICORE_CORE_NUM, &cores) != ACL_SUCCESS) {
        return 20;
    }
    return (cores > 0) ? cores : 20;
}

static bool HasValidNlBuffers(
    void* pos_dev, void* box_dev, void* idx_dev, void* dist_dev, void* num_dev) {
    bool inputs_ok = (pos_dev != nullptr) && (box_dev != nullptr);
    bool outputs_ok = (idx_dev != nullptr) && (dist_dev != nullptr) && (num_dev != nullptr);
    return inputs_ok && outputs_ok;
}

aclError RunNeighborListPbcFixedKHost(
    void* pos_dev,
    void* box_dev,
    void* idx_dev,
    void* dist_dev,
    void* num_dev,
    const NlPbcTensorDims& dims,
    int64_t core_count,
    aclrtStream stream) {
    if (!HasValidNlBuffers(pos_dev, box_dev, idx_dev, dist_dev, num_dev)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    NlPbcTilingParam tiling;
    if (!ComputeNlPbcTiling(dims.num_batches, dims.num_atoms, dims.top_k, dims.r_cut, core_count, tiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* ws_dev = nullptr;
    if (tiling.workspace_bytes > 0u) {
        aclError merr = aclrtMalloc(&ws_dev, static_cast<size_t>(tiling.workspace_bytes), ACL_MEM_MALLOC_HUGE_FIRST);
        if (merr != ACL_SUCCESS) {
            return merr;
        }
    }
    uint32_t rc = aclrtlaunch_neighbor_list_pbc_fixed_k_kernel(
        static_cast<uint32_t>(tiling.aic_blocks),
        stream,
        pos_dev,
        box_dev,
        idx_dev,
        dist_dev,
        num_dev,
        ws_dev,
        tiling.num_batches,
        tiling.num_atoms,
        tiling.top_k,
        tiling.r_cut,
        tiling.grid_chunks,
        tiling.regime);
    if (ws_dev != nullptr) {
        aclError serr = aclrtSynchronizeStream(stream);
        aclrtFree(ws_dev);
        if (serr != ACL_SUCCESS && rc == 0u) {
            return serr;
        }
    }
    return (rc == 0u) ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

}

extern "C" aclError aclnnNeighborListPbcFixedK(
    void* pos_dev,
    void* box_dev,
    void* idx_dev,
    void* dist_dev,
    void* num_dev,
    int64_t num_batches,
    int64_t num_atoms,
    int64_t top_k,
    float r_cut,
    aclrtStream stream) {
    qiji_nl_host::NlPbcTensorDims dims;
    dims.num_batches = num_batches;
    dims.num_atoms = num_atoms;
    dims.top_k = top_k;
    dims.r_cut = r_cut;
    int64_t cores = qiji_nl_host::QueryNlAicCoreCount();
    return qiji_nl_host::RunNeighborListPbcFixedKHost(
        pos_dev, box_dev, idx_dev, dist_dev, num_dev, dims, cores, stream);
}
