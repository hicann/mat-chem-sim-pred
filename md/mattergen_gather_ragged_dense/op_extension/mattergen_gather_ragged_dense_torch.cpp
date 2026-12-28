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

#include "../op_kernel/mattergen_gather_ragged_dense_tiling.h"
#include "acl/acl.h"
#include "ops.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

void mattergen_grd_zero_kernel(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* out, uint8_t* idEdge,
                               uint8_t* idSlot, uint8_t* flat, uint32_t numWords, uint32_t zeroWordsPerCore,
                               uint32_t zeroBlockNum, uint32_t numRows, uint32_t kmax, uint32_t rowsPerCore,
                               uint32_t copyBlockNum);
void mattergen_grd_copy_kernel(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* src, uint8_t* idSrc,
                               uint8_t* flat, uint8_t* out, uint32_t numRows, uint32_t numEdges, uint32_t kmax,
                               uint32_t numCols, uint32_t rowsPerCore, uint32_t blockNum);

namespace ascend_kernel
{
namespace
{
int64_t VectorCoreNum()
{
    static int64_t cached = 0;
    if (cached > 0)
    {
        return cached;
    }
    int32_t deviceId = -1;
    if (aclrtGetDevice(&deviceId) != ACL_SUCCESS)
    {
        return 1;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0)
    {
        return 1;
    }
    cached = cores;
    return cached;
}

void CheckGatherMetadata(const at::Tensor& src, const at::Tensor& idSrc, const at::Tensor& idEdge,
                         const at::Tensor& idSlot)
{
    TORCH_CHECK(
        src.is_privateuseone() && idSrc.is_privateuseone() && idEdge.is_privateuseone() && idSlot.is_privateuseone(),
        "gather_ragged_dense: all tensors must be on NPU");
    TORCH_CHECK(src.dim() == 2, "gather_ragged_dense: src must be [E, C]");
    TORCH_CHECK(src.scalar_type() == at::kFloat, "gather_ragged_dense: src must be float32");
    TORCH_CHECK(idSrc.dim() == 1 && idEdge.dim() == 1 && idSlot.dim() == 1,
                "gather_ragged_dense: index tensors must be 1-D");
    TORCH_CHECK(
        idSrc.scalar_type() == at::kLong && idEdge.scalar_type() == at::kLong && idSlot.scalar_type() == at::kLong,
        "gather_ragged_dense: index tensors must be int64");
}

void CheckGatherGeometry(const at::Tensor& src, const at::Tensor& idSrc, const at::Tensor& idEdge,
                         const at::Tensor& idSlot, int64_t numEdges, int64_t kmax)
{
    const int64_t device = src.get_device();
    TORCH_CHECK(idSrc.get_device() == device && idEdge.get_device() == device && idSlot.get_device() == device,
                "gather_ragged_dense: all tensors must be on the same NPU device");
    const int64_t numRows = idSrc.size(0);
    TORCH_CHECK(idEdge.size(0) == numRows && idSlot.size(0) == numRows,
                "gather_ragged_dense: index lengths must match");
    TORCH_CHECK(numEdges >= 0 && kmax >= 0, "gather_ragged_dense: num_edges and kmax must be non-negative");
    TORCH_CHECK(src.size(0) == numEdges, "gather_ragged_dense: src.size(0) must equal num_edges");
    const int64_t numCols = src.size(1);
    TORCH_CHECK(numCols > 0 && numCols % 8 == 0 &&
                    numCols * static_cast<int64_t>(sizeof(float)) <= MATTERGEN_GRD_COPY_TILE_BYTES,
                "gather_ragged_dense: C must be a positive multiple of 8 and one row must fit the 16 KiB UB tile");
}

MattergenGrdSchedule BuildGatherSchedule(int64_t numRows, int64_t numEdges, int64_t kmax, int64_t numCols)
{
    MattergenGrdSchedule schedule;
    TORCH_CHECK(MattergenGrdBuildSchedule(static_cast<uint64_t>(numRows), static_cast<uint64_t>(numEdges),
                                          static_cast<uint64_t>(kmax), static_cast<uint64_t>(numCols),
                                          static_cast<uint32_t>(VectorCoreNum()), schedule),
                "gather_ragged_dense: invalid empty destination or shape exceeds kernel limits");
    return schedule;
}

struct ContiguousGatherInputs
{
    at::Tensor src, idSrc, idEdge, idSlot;
};

ContiguousGatherInputs MakeGatherInputsContiguous(const at::Tensor& src, const at::Tensor& idSrc,
                                                  const at::Tensor& idEdge, const at::Tensor& idSlot)
{
    return {src.contiguous(), idSrc.contiguous(), idEdge.contiguous(), idSlot.contiguous()};
}

void LaunchGatherKernels(const ContiguousGatherInputs& inputs, const at::Tensor& out, const at::Tensor& workspace,
                         const MattergenGrdSchedule& schedule, aclrtStream stream)
{
    uint8_t* srcPtr = reinterpret_cast<uint8_t*>(inputs.src.mutable_data_ptr());
    uint8_t* idSrcPtr = reinterpret_cast<uint8_t*>(inputs.idSrc.mutable_data_ptr());
    uint8_t* idEdgePtr = reinterpret_cast<uint8_t*>(inputs.idEdge.mutable_data_ptr());
    uint8_t* idSlotPtr = reinterpret_cast<uint8_t*>(inputs.idSlot.mutable_data_ptr());
    uint8_t* outPtr = reinterpret_cast<uint8_t*>(out.mutable_data_ptr());
    uint8_t* flatPtr = schedule.flatBytes == 0U ? nullptr : reinterpret_cast<uint8_t*>(workspace.mutable_data_ptr());

    // Tensor capture extends storage lifetime through deferred task execution.
    // Zero/flat generation and gather-copy are ordered on this same stream.
    auto aclCall = [inputs, out, workspace, stream, srcPtr, idSrcPtr, idEdgePtr, idSlotPtr, outPtr, flatPtr,
                    schedule]() -> int
    {
        mattergen_grd_zero_kernel(schedule.publicBlockNum, nullptr, stream, outPtr, idEdgePtr, idSlotPtr, flatPtr,
                                  schedule.numWords, schedule.zeroWordsPerCore, schedule.zeroBlockNum, schedule.numRows,
                                  schedule.kmax, schedule.rowsPerCore, schedule.copyBlockNum);
        if (schedule.numRows != 0U)
        {
            mattergen_grd_copy_kernel(schedule.copyBlockNum, nullptr, stream, srcPtr, idSrcPtr, flatPtr, outPtr,
                                      schedule.numRows, schedule.numEdges, schedule.kmax, schedule.numCols,
                                      schedule.rowsPerCore, schedule.copyBlockNum);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("gather_ragged_dense", aclCall);
}
}  // namespace

at::Tensor gather_ragged_dense_torch(const at::Tensor& src, const at::Tensor& id_src, const at::Tensor& id_edge,
                                     const at::Tensor& id_slot, int64_t num_edges, int64_t kmax)
{
    CheckGatherMetadata(src, id_src, id_edge, id_slot);
    CheckGatherGeometry(src, id_src, id_edge, id_slot, num_edges, kmax);
    const int64_t numRows = id_src.size(0);
    const int64_t numCols = src.size(1);
    const MattergenGrdSchedule schedule = BuildGatherSchedule(numRows, num_edges, kmax, numCols);
    const ContiguousGatherInputs inputs = MakeGatherInputsContiguous(src, id_src, id_edge, id_slot);

    at::Tensor out = at::empty({num_edges, kmax, numCols}, src.options());
    if (schedule.numWords == 0U)
    {
        return out;
    }
    at::Tensor workspace = at::empty({static_cast<int64_t>(schedule.flatBytes)}, src.options().dtype(at::kByte));
    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    LaunchGatherKernels(inputs, out, workspace, schedule, stream);
    return out;
}
}  // namespace ascend_kernel
