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

#include "aclnn_auto_corr_fused_aggregate.h"
#include "../../common/acl_probe_utils.h"

#include <memory>

namespace autocorr_probe {

using namespace timeseries_examples;

class AutoCorrTensors {
public:
    bool Init(const std::vector<int64_t>& shape, const std::vector<float>& query, const std::vector<float>& key,
              const std::vector<float>& value)
    {
        if (!dQuery_.CopyFrom(query) || !dKey_.CopyFrom(key) || !dValue_.CopyFrom(value) ||
            !dOutput_.Allocate(query.size() * sizeof(float))) {
            return false;
        }
        query_ = std::make_unique<Tensor>(shape, ACL_FLOAT, dQuery_.Get());
        key_ = std::make_unique<Tensor>(shape, ACL_FLOAT, dKey_.Get());
        value_ = std::make_unique<Tensor>(shape, ACL_FLOAT, dValue_.Get());
        output_ = std::make_unique<Tensor>(shape, ACL_FLOAT, dOutput_.Get());
        return query_->IsValid() && key_->IsValid() && value_->IsValid() && output_->IsValid();
    }

    bool Run(int64_t topK, aclrtStream stream, double* elapsedMs = nullptr) const
    {
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto status = aclnnAutoCorrFusedAggregateGetWorkspaceSize(
            query_->Get(), key_->Get(), value_->Get(), topK, output_->Get(), &bytes, &executor);
        if (!ProbeRuntime::CheckStatus(status, "aclnnAutoCorrFusedAggregateGetWorkspaceSize")) {
            return false;
        }
        ProbeWorkspace workspace;
        if (!workspace.Reserve(bytes) ||
            !ProbeRuntime::CheckStatus(aclnnAutoCorrFusedAggregate(workspace.Get(), bytes, executor, stream),
                                       "aclnnAutoCorrFusedAggregate") ||
            !ProbeRuntime::CheckStatus(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")) {
            return false;
        }
        if (elapsedMs != nullptr) {
            // Keep the benchmark's original double millisecond clock subtraction.
            using Milliseconds = std::chrono::duration<double, std::milli>;
            *elapsedMs = Milliseconds(Clock::now().time_since_epoch()).count() -
                         Milliseconds(start.time_since_epoch()).count();
        }
        return true;
    }

    bool CopyOutput(std::vector<float>& output) const { return dOutput_.CopyTo(output); }

private:
    DeviceBuffer dQuery_, dKey_, dValue_, dOutput_;
    std::unique_ptr<Tensor> query_, key_, value_, output_;
};

}  // namespace autocorr_probe
