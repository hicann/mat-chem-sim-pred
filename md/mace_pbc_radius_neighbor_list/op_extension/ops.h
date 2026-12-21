/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_H
#define OPS_H

#include <torch/extension.h>

#include <tuple>

namespace ascend_kernel
{

// mace_pbc_radius_neighbor_list — PBC 半径邻表（v2；V1 非 PBC 算子已删除，
// 非 PBC 场景由本算子以 shifts=[(0,0,0)] 方式覆盖）
// 契约见 docs/PBC_SEMANTICS.md；e_max / max_graph_n 由调用方 host 侧预计算
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_pbc_radius_neighbor_list_torch(
    const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell, const at::Tensor& shifts, double cutoff,
    int64_t eMax, int64_t maxGraphN);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_pbc_radius_neighbor_list_meta(
    const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell, const at::Tensor& shifts, double cutoff,
    c10::SymInt eMax, c10::SymInt maxGraphN);

}  // namespace ascend_kernel

#endif  // OPS_H
