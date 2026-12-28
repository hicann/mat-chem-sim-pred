/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <tuple>

#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
void mattergen_sorted_csr_triplet_enumerate_direct_prep_kernel(uint32_t, void*, aclrtStream, uint8_t*, uint8_t*,
                                                               uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t,
                                                               uint32_t);
void mattergen_sorted_csr_triplet_enumerate_direct_write_kernel(uint32_t, void*, aclrtStream, uint8_t*, uint8_t*,
                                                                uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                                                uint8_t*, uint32_t, uint32_t);
namespace ascend_kernel
{
std::tuple<at::Tensor, at::Tensor, at::Tensor> sorted_triplets_fused_torch(const at::Tensor& sorted_value,
                                                                           const at::Tensor& rowptr,
                                                                           const at::Tensor& query)
{
    TORCH_CHECK(sorted_value.is_privateuseone() && rowptr.is_privateuseone() && query.is_privateuseone(),
                "sorted_triplets_fused: all tensors must be on NPU");
    TORCH_CHECK(sorted_value.dim() == 1 && rowptr.dim() == 1 && query.dim() == 1,
                "sorted_triplets_fused: inputs must be 1-D");
    TORCH_CHECK(sorted_value.scalar_type() == at::kLong && rowptr.scalar_type() == at::kLong &&
                    query.scalar_type() == at::kLong,
                "sorted_triplets_fused: inputs must be int64");
    TORCH_CHECK(rowptr.numel() >= 1 && rowptr.numel() - 1 <= std::numeric_limits<int32_t>::max() &&
                    sorted_value.numel() <= std::numeric_limits<int32_t>::max() &&
                    query.numel() <= std::numeric_limits<int32_t>::max(),
                "sorted_triplets_fused: invalid size");
    at::Tensor value = sorted_value.contiguous(), ptr = rowptr.contiguous(), qry = query.contiguous();
    auto options = at::TensorOptions().dtype(at::kLong).device(value.device());
    const int64_t q64 = qry.numel();
    at::Tensor offset = at::empty({q64 + 1}, options), total = at::empty({1}, options);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto prep = [value, ptr, qry, offset, total, stream]() -> int
    {
        mattergen_sorted_csr_triplet_enumerate_direct_prep_kernel(
            1, nullptr, stream, reinterpret_cast<uint8_t*>(value.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(ptr.mutable_data_ptr()), reinterpret_cast<uint8_t*>(qry.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(offset.mutable_data_ptr()), reinterpret_cast<uint8_t*>(total.mutable_data_ptr()),
            static_cast<uint32_t>(qry.numel()), static_cast<uint32_t>(value.numel()),
            static_cast<uint32_t>(ptr.numel() - 1));
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("sorted_triplets_fused_prep", prep);
    const int64_t count = total.to(at::kCPU).item<int64_t>();
    TORCH_CHECK(count >= 0, "sorted_triplets_fused: malformed CSR, query row, or missing self edge");
    TORCH_CHECK(count <= std::numeric_limits<uint32_t>::max(), "sorted_triplets_fused: too many triplets");
    at::Tensor ba = at::empty({count}, options), ca = at::empty({count}, options), rag = at::empty({count}, options);
    if (count != 0)
    {
        auto write = [value, ptr, qry, offset, total, ba, ca, rag, stream, count]() -> int
        {
            mattergen_sorted_csr_triplet_enumerate_direct_write_kernel(
                1, nullptr, stream, reinterpret_cast<uint8_t*>(value.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(ptr.mutable_data_ptr()), reinterpret_cast<uint8_t*>(qry.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(offset.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(total.mutable_data_ptr()), reinterpret_cast<uint8_t*>(ba.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(ca.mutable_data_ptr()), reinterpret_cast<uint8_t*>(rag.mutable_data_ptr()),
                static_cast<uint32_t>(qry.numel()), static_cast<uint32_t>(count));
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("sorted_triplets_fused_write", write);
    }
    return std::make_tuple(ba, ca, rag);
}
}  // namespace ascend_kernel
