/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/library.h>

#include "ops.h"

namespace
{

// [契约] docs/PBC_SEMANTICS.md（v2，PBC）
//   e_max / max_graph_n 由调用方 host 侧预计算（零 D2H 纪律）：
//   e_max = Σ_b [n_b(n_b−1)·S + n_b·(S−1)]；max_graph_n = max_b n_b
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mace_pbc_radius_neighbor_list(Tensor positions, Tensor ptr, Tensor cell, Tensor shifts, "
        "float cutoff, SymInt e_max, SymInt max_graph_n) -> "
        "(Tensor edge_index, Tensor unit_shifts, Tensor num_edges_per_graph, Tensor num_edges_total)");
}

// NPU 实现（PrivateUse1）
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mace_pbc_radius_neighbor_list", TORCH_FN(ascend_kernel::mace_pbc_radius_neighbor_list_torch));
}

// Meta backend（v2 PBC）：e_max 由调用方传入（SymInt），直接采用
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_pbc_radius_neighbor_list_meta(
    const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell, const at::Tensor& shifts, double cutoff,
    c10::SymInt eMax, c10::SymInt maxGraphN)
{
    c10::SymInt b = (ptr.sym_numel() >= 2) ? (ptr.sym_numel() - 1) : c10::SymInt(1);
    return {at::empty_symint({2, eMax}, positions.options().dtype(at::kInt)),
            at::empty_symint({3, eMax}, positions.options().dtype(at::kInt)),
            at::empty_symint({b}, positions.options().dtype(at::kInt)),
            at::empty({1}, positions.options().dtype(at::kInt))};
}

TORCH_LIBRARY_IMPL(npu, Meta, m) { m.impl("mace_pbc_radius_neighbor_list", &mace_pbc_radius_neighbor_list_meta); }

}  // namespace
