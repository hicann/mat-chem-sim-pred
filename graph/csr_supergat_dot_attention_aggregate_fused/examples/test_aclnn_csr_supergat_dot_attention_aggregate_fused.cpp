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

#include "../../attention_example_common.h"
#include "csr_supergat_dot_attention_aggregate_fused_host.h"

int main(int argc, char** argv)
{
    AttentionExample::Runtime runtime(AclExample::DeviceFromArgs(argc, argv));
    AttentionExample::Buffers buffers;
    const std::vector<int32_t> row{0, 2, 3}, source{0, 1, 0};
    const std::vector<float> projected{1.0F, 3.0F};
    const std::vector<float> expected{2.761594F, 1.0F};
    std::vector<float> output(2, 0.0F);
    void* dRow = buffers.Copy(row);
    void* dSource = buffers.Copy(source);
    void* dProjected = buffers.Copy(projected);
    void* dOutput = buffers.Allocate(output.size() * sizeof(float), "output");
    const uint64_t bytes = aclnnCsrSuperGatDotAttentionAggregateFusedGetWorkspaceSize(2, 3, 1, 1, 2);
    void* workspace = buffers.Allocate(bytes, "workspace");
    const auto status = aclnnCsrSuperGatDotAttentionAggregateFused(
        dRow, dSource, dProjected, dOutput, 2, 3, 1, 1, 2, 0, 0.2F, workspace, bytes, runtime.Stream());
    AttentionExample::Check(status, "launch");
    AclExample::CopyOut(&output, dOutput, runtime.Stream());
    return AttentionExample::WithinTolerance(output, expected, 1.0e-5F) ? 0 : 1;
}
