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
#include "mesh_edge_message_passing_host.h"

namespace {

int MempTestExpectInvalid(int32_t rc, const char* label)
{
    if (rc != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[MEMP_UT] FAIL " << label << ": status=" << rc << "\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int mempFails = 0;
    int mempSentinel = 0;
    void* const p = &mempSentinel;
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(nullptr, p, p, p, p, p, p, p, p, 2, 1, 2, 1, 0, true, 20, p), "null_node");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, nullptr, p, p, p, p, p, p, p, 2, 1, 2, 1, 0, true, 20, p), "null_ei");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, nullptr, 2, 1, 2, 1, 0, true, 20, p), "null_eo");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, 1, 2, 1, 0, true, 20, nullptr), "null_stream");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 0, 1, 2, 1, 0, true, 20, p), "zero_nodes");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, -1, 2, 1, 0, true, 20, p), "neg_edges");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, 1, 257, 1, 0, true, 20, p), "dn_gt_256");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, 1, 2, 257, 0, true, 20, p), "de_gt_256");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, 1, 2, 1, 2, true, 20, p), "bad_act");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 2, 1, 2, 1, 0, true, 0, p), "zero_cores");
    mempFails += MempTestExpectInvalid(aclnnMeshEdgeMessagePassing(p, p, p, p, p, p, p, p, p, 1000000, 4000000, 256, 256, 0, true, 20, p), "joint_limit");
    if (mempFails != 0) {
        return 1;
    }
    std::cout << "mesh_edge_message_passing host UT passed.\n";
    return 0;
}
