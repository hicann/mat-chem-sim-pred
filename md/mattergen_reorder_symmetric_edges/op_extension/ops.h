/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_REORDER_SYMMETRIC_EDGES_OPS_H_
#define MATTERGEN_REORDER_SYMMETRIC_EDGES_OPS_H_

#include <torch/extension.h>

#include <tuple>

namespace ascend_kernel
{
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> reorder_symmetric_edges_fused_torch(
    const at::Tensor& edge_index, const at::Tensor& cell_offsets, const at::Tensor& neighbors,
    const at::Tensor& edge_dist, const at::Tensor& edge_vector);
}  // namespace ascend_kernel

#endif  // MATTERGEN_REORDER_SYMMETRIC_EDGES_OPS_H_
