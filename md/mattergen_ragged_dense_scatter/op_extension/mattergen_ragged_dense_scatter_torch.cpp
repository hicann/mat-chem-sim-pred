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

#include "../op_host/mattergen_ragged_dense_scatter_plan.h"
#include "acl/acl.h"
#include "ops.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

void mattergen_ragged_dense_scatter_zero_direct(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* out,
                                                uint64_t numWords, uint64_t wordsPerCore, uint32_t tailU16,
                                                uint32_t zeroBlocks);
void mattergen_ragged_dense_scatter_copy_direct(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* src,
                                                uint8_t* idEdge, uint8_t* idSlot, uint8_t* out, uint32_t numRows,
                                                uint64_t outputRows, uint32_t kmax, uint32_t numCols,
                                                uint32_t rowsPerCore, uint32_t dtype);

namespace ascend_kernel
{
namespace
{
using mattergen_rds_detail::Plan;

uint32_t VectorCoreNum()
{
    int32_t device = -1;
    TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS, "ragged_dense_scatter: failed to get current NPU");
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0 &&
                    cores <= static_cast<int64_t>(UINT32_MAX),
                "ragged_dense_scatter: failed to get a valid vector core count");
    return static_cast<uint32_t>(cores);
}

uint32_t DtypeCode(at::ScalarType dtype)
{
    if (dtype == at::kFloat) return mattergen_rds_detail::kDtypeFloat32;
    if (dtype == at::kHalf) return mattergen_rds_detail::kDtypeFloat16;
    return mattergen_rds_detail::kDtypeBFloat16;
}
}  // namespace

at::Tensor ragged_dense_scatter_torch(const at::Tensor& src, const at::Tensor& id_edge, const at::Tensor& id_slot,
                                      int64_t num_edges, int64_t kmax)
{
    TORCH_CHECK(src.is_privateuseone() && id_edge.is_privateuseone() && id_slot.is_privateuseone(),
                "ragged_dense_scatter: all inputs must be on NPU");
    const int64_t device = src.get_device();
    TORCH_CHECK(id_edge.get_device() == device && id_slot.get_device() == device,
                "ragged_dense_scatter: all inputs must be on the same NPU");
    TORCH_CHECK(src.dim() == 2, "ragged_dense_scatter: src must be [T, C]");
    TORCH_CHECK(id_edge.dim() == 1 && id_slot.dim() == 1, "ragged_dense_scatter: index tensors must be 1-D");
    TORCH_CHECK(id_edge.scalar_type() == at::kLong && id_slot.scalar_type() == at::kLong,
                "ragged_dense_scatter: index tensors must be int64");
    TORCH_CHECK(id_edge.numel() == src.size(0) && id_slot.numel() == src.size(0),
                "ragged_dense_scatter: index lengths must equal src.size(0)");
    const auto dtype = src.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf,
                "ragged_dense_scatter: only float32, bfloat16 and float16 are supported");

    Plan plan;
    TORCH_CHECK(mattergen_rds_detail::MakePlan(src.size(0), src.size(1), num_edges, kmax,
                                               static_cast<uint64_t>(src.element_size()), VectorCoreNum(), plan),
                "ragged_dense_scatter: invalid, empty-destination, overflowing or unsupported shape");
    at::Tensor out = at::empty({num_edges, kmax, src.size(1)}, src.options());
    if (plan.outputBytes == 0U)
    {
        return out;
    }

    at::Tensor srcContiguous = src.contiguous();
    at::Tensor edgeContiguous = id_edge.contiguous();
    at::Tensor slotContiguous = id_slot.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    uint8_t* outPtr = reinterpret_cast<uint8_t*>(out.mutable_data_ptr());
    uint8_t* srcPtr = reinterpret_cast<uint8_t*>(srcContiguous.mutable_data_ptr());
    uint8_t* edgePtr = reinterpret_cast<uint8_t*>(edgeContiguous.mutable_data_ptr());
    uint8_t* slotPtr = reinterpret_cast<uint8_t*>(slotContiguous.mutable_data_ptr());
    const uint32_t dtypeCode = DtypeCode(dtype);

    auto launch = [out, srcContiguous, edgeContiguous, slotContiguous, stream, outPtr, srcPtr, edgePtr, slotPtr, plan,
                   dtypeCode]() -> int
    {
        mattergen_ragged_dense_scatter_zero_direct(plan.zeroBlocks, nullptr, stream, outPtr, plan.numWords,
                                                   plan.wordsPerCore, plan.tailU16, plan.zeroBlocks);
        if (plan.numRows > 0U)
        {
            mattergen_ragged_dense_scatter_copy_direct(plan.copyBlocks, nullptr, stream, srcPtr, edgePtr, slotPtr,
                                                       outPtr, plan.numRows, plan.outputRows, plan.kmax, plan.numCols,
                                                       plan.rowsPerCore, dtypeCode);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("ragged_dense_scatter", launch);
    return out;
}
}  // namespace ascend_kernel
