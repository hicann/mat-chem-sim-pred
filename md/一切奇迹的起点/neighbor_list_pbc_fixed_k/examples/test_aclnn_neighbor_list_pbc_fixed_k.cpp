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
#include <vector>
#include "acl/acl.h"
#include "neighbor_list_pbc_fixed_k_host.h"

namespace qiji_nl_ex {

struct ExBuffers {
    void* pos_dev = nullptr;
    void* box_dev = nullptr;
    void* idx_dev = nullptr;
    void* dist_dev = nullptr;
    void* num_dev = nullptr;
};

static void FreeExBuffers(ExBuffers& buf) {
    if (buf.pos_dev != nullptr) {
        aclrtFree(buf.pos_dev);
    }
    if (buf.box_dev != nullptr) {
        aclrtFree(buf.box_dev);
    }
    if (buf.idx_dev != nullptr) {
        aclrtFree(buf.idx_dev);
    }
    if (buf.dist_dev != nullptr) {
        aclrtFree(buf.dist_dev);
    }
    if (buf.num_dev != nullptr) {
        aclrtFree(buf.num_dev);
    }
}

static bool InitExBuffers(ExBuffers& buf) {
    std::vector<float> pos = {
        1.0f, 1.0f, 1.0f,
        9.0f, 1.0f, 1.0f,
        2.0f, 2.0f, 2.0f,
        5.0f, 5.0f, 5.0f
    };
    std::vector<float> box = {
        10.0f, 0.0f, 0.0f,
        0.0f, 10.0f, 0.0f,
        0.0f, 0.0f, 10.0f
    };
    size_t pos_bytes = pos.size() * sizeof(float);
    size_t box_bytes = box.size() * sizeof(float);
    size_t idx_bytes = 16u * sizeof(int32_t);
    size_t dist_bytes = 16u * sizeof(float);
    size_t num_bytes = 4u * sizeof(int32_t);
    bool alloc_ok =
        (aclrtMalloc(&buf.pos_dev, pos_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.box_dev, box_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.idx_dev, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.dist_dev, dist_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.num_dev, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    if (!alloc_ok) {
        return false;
    }
    bool copy_ok =
        (aclrtMemcpy(buf.pos_dev, pos_bytes, pos.data(), pos_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(buf.box_dev, box_bytes, box.data(), box_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    return copy_ok;
}

static int RunExampleCase(aclrtStream stream) {
    ExBuffers buf;
    if (!InitExBuffers(buf)) {
        FreeExBuffers(buf);
        return 1;
    }
    aclError err = aclnnNeighborListPbcFixedK(
        buf.pos_dev, buf.box_dev, buf.idx_dev, buf.dist_dev, buf.num_dev,
        1, 4, 4, 3.0f, stream);
    if (err != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        FreeExBuffers(buf);
        return 2;
    }
    std::vector<int32_t> idx_h(16, -1);
    std::vector<float> dist_h(16, 0.0f);
    std::vector<int32_t> num_h(4, 0);
    aclrtMemcpy(idx_h.data(), 64u, buf.idx_dev, 64u, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(dist_h.data(), 64u, buf.dist_dev, 64u, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(num_h.data(), 16u, buf.num_dev, 16u, ACL_MEMCPY_DEVICE_TO_HOST);
    FreeExBuffers(buf);
    bool pass = (num_h[0] == 2) && (idx_h[0] == 2) && (idx_h[1] == 1) && (num_h[3] == 0);
    float d0 = std::sqrt(3.0f);
    if (std::fabs(dist_h[0] - d0) > 1e-4f || std::fabs(dist_h[1] - 2.0f) > 1e-4f) {
        pass = false;
    }
    return pass ? 0 : 3;
}

}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 10;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        aclFinalize();
        return 11;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return 12;
    }
    int rc = qiji_nl_ex::RunExampleCase(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::cout << (rc == 0 ? "Example PASS" : "Example FAIL") << std::endl;
    return rc;
}
