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
void mattergen_get_triplets_direct_prep_kernel(uint32_t, void*, aclrtStream, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                               uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
void mattergen_get_triplets_direct_write_kernel(uint32_t, void*, aclrtStream, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                                uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
namespace ascend_kernel
{
std::tuple<at::Tensor, at::Tensor, at::Tensor> get_triplets_fused_torch(const at::Tensor& edge_index, int64_t num_atoms)
{
    TORCH_CHECK(edge_index.is_privateuseone(), "get_triplets_fused: edge_index must be on NPU");
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2 && edge_index.scalar_type() == at::kLong,
                "get_triplets_fused: edge_index must be int64 [2,E]");
    TORCH_CHECK(num_atoms > 0 && num_atoms <= std::numeric_limits<int32_t>::max() &&
                    edge_index.size(1) <= std::numeric_limits<int32_t>::max(),
                "get_triplets_fused: invalid num_atoms or edge count");
    at::Tensor edge = edge_index.contiguous();
    const int64_t e64 = edge.size(1);
    const uint32_t e = static_cast<uint32_t>(e64), n = static_cast<uint32_t>(num_atoms);
    auto options = at::TensorOptions().dtype(at::kLong).device(edge.device());
    at::Tensor degree = at::empty({num_atoms}, options), start = at::empty({num_atoms + 1}, options);
    at::Tensor target = at::empty({e64}, options), csr = at::empty({e64}, options);
    at::Tensor fill = at::empty({num_atoms}, options), offset = at::empty({e64 + 1}, options);
    at::Tensor total = at::empty({1}, options);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto prep = [edge, degree, start, target, csr, fill, offset, total, stream, e, n]() -> int
    {
        mattergen_get_triplets_direct_prep_kernel(
            1, nullptr, stream, reinterpret_cast<uint8_t*>(edge.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(degree.mutable_data_ptr()), reinterpret_cast<uint8_t*>(start.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(target.mutable_data_ptr()), reinterpret_cast<uint8_t*>(csr.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(fill.mutable_data_ptr()), reinterpret_cast<uint8_t*>(offset.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(total.mutable_data_ptr()), e, n);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("get_triplets_fused_prep", prep);
    const int64_t count = total.to(at::kCPU).item<int64_t>();
    TORCH_CHECK(count >= 0, "get_triplets_fused: edge indices must be in [0,num_atoms)");
    TORCH_CHECK(count <= std::numeric_limits<uint32_t>::max(), "get_triplets_fused: too many triplets");
    at::Tensor ba = at::empty({count}, options), ca = at::empty({count}, options), rag = at::empty({count}, options);
    if (count != 0)
    {
        auto write = [target, start, csr, offset, total, ba, ca, rag, stream, e, count]() -> int
        {
            mattergen_get_triplets_direct_write_kernel(
                1, nullptr, stream, reinterpret_cast<uint8_t*>(target.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(start.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(csr.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(offset.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(total.mutable_data_ptr()), reinterpret_cast<uint8_t*>(ba.mutable_data_ptr()),
                reinterpret_cast<uint8_t*>(ca.mutable_data_ptr()), reinterpret_cast<uint8_t*>(rag.mutable_data_ptr()),
                e, static_cast<uint32_t>(count));
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("get_triplets_fused_write", write);
    }
    return std::make_tuple(ba, ca, rag);
}
}  // namespace ascend_kernel
