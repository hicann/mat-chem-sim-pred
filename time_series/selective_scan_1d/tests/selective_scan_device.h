/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "../../../common/inc/acl_example_utils.h"
#include "../../common/test_vector_utils.h"
#include "selective_scan_1d_host.h"

namespace selective_scan_examples {

struct Shape {
    int64_t batch;
    int64_t length;
    int64_t dim;
    int64_t state;
};

class DeviceScan {
public:
    DeviceScan(Shape shape, const std::vector<float>& u, const std::vector<float>& delta,
               const std::vector<float>& a, const std::vector<float>& b,
               const std::vector<float>& c, const std::vector<float>& d)
        : shape_(shape), u_(buffers_.Copy(u)), delta_(buffers_.Copy(delta)), a_(buffers_.Copy(a)),
          b_(buffers_.Copy(b)), c_(buffers_.Copy(c)), d_(buffers_.Copy(d)),
          output_(buffers_.Allocate(u.size() * sizeof(float))),
          workspaceBytes_(aclnnSelectiveScan1DGetWorkspaceSize(shape.batch, shape.length, shape.dim, shape.state)),
          workspace_(buffers_.Allocate(workspaceBytes_))
    {
    }

    void Launch(aclrtStream stream) const
    {
        AclExample::Check(static_cast<aclError>(aclnnSelectiveScan1D(
            u_, delta_, a_, b_, c_, d_, output_, shape_.batch, shape_.length, shape_.dim, shape_.state,
            workspace_, workspaceBytes_, stream)), "aclnnSelectiveScan1D");
    }

    void CopyOutput(std::vector<float>& host) const { AclExample::CopyOutput(&host, output_); }

private:
    Shape shape_;
    AclExample::Buffers buffers_;
    void* u_;
    void* delta_;
    void* a_;
    void* b_;
    void* c_;
    void* d_;
    void* output_;
    uint64_t workspaceBytes_;
    void* workspace_;
};

}  // namespace selective_scan_examples
