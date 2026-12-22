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
#include <torch/library.h>

#include "ops.h"

namespace
{

// [契约] TRIAGE §0（MACE-OFF23_small 块主序 mul_ir，无归一化因子）+ DESIGN §2
// forward 返回 4 元组（H2 裁定方案 (a) 的 receiver-CSR 子集；sender-CSR 留待
// Phase 2 融合 backward 时扩展，Python 集成层只取 out）：
//   out[N,1536] f32 / csr_offsets[N+1] i32 / csr_e[E] i32 / csr_snd[E] i32
//
// Phase-3（mace_sma_wrapper_slim D3）：新入口 mace_scatter_mul_add_with_csr——
// CSR 三元组必填（无 sma_bwd 的可空三态：本入口的存在意义就是"带 CSR 来"），
// 跳过 CSR 重建；返回回显（可能物化过的）CSR，使 ctx.csr 恒为 padded-conformant
// 形态。守卫/早退与原入口同款 + CSR 守卫（含 MED-1 is_contiguous）。
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mace_scatter_mul_add(Tensor node_feats, Tensor edge_attrs, Tensor tp_weights, "
        "Tensor edge_index) -> (Tensor out, Tensor csr_offsets, Tensor csr_e, Tensor csr_snd)");
    m.def(
        "mace_scatter_mul_add_with_csr(Tensor node_feats, Tensor edge_attrs, Tensor tp_weights, "
        "Tensor csr_offsets, Tensor csr_e, Tensor csr_snd) -> "
        "(Tensor out, Tensor csr_offsets, Tensor csr_e, Tensor csr_snd)");
}

// NPU 实现（PrivateUse1）
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mace_scatter_mul_add", TORCH_FN(ascend_kernel::mace_scatter_mul_add_torch));
    m.impl("mace_scatter_mul_add_with_csr", TORCH_FN(ascend_kernel::mace_scatter_mul_add_with_csr_torch));
}

// Meta backend：形状/dtype 推导（SymInt）
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_meta(const at::Tensor& node_feats,
                                                                                     const at::Tensor& edge_attrs,
                                                                                     const at::Tensor& tp_weights,
                                                                                     const at::Tensor& edge_index)
{
    const c10::SymInt n = node_feats.sym_size(0);
    const c10::SymInt e = edge_attrs.sym_size(0);
    return {at::empty_symint({n, 1536}, node_feats.options()),
            at::empty_symint({n + c10::SymInt(1)}, node_feats.options().dtype(at::kInt)),
            at::empty_symint({e}, node_feats.options().dtype(at::kInt)),
            at::empty_symint({e}, node_feats.options().dtype(at::kInt))};
}

// Meta backend（D3 对称推导）：回显 CSR 形状 = 输入 CSR 形状（值等价回显契约）
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_with_csr_meta(
    const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
    const at::Tensor& csr_offsets, const at::Tensor& csr_e, const at::Tensor& csr_snd)
{
    const c10::SymInt n = node_feats.sym_size(0);
    return {at::empty_symint({n, 1536}, node_feats.options()),
            at::empty_symint(csr_offsets.sym_sizes(), node_feats.options().dtype(at::kInt)),
            at::empty_symint(csr_e.sym_sizes(), node_feats.options().dtype(at::kInt)),
            at::empty_symint(csr_snd.sym_sizes(), node_feats.options().dtype(at::kInt))};
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("mace_scatter_mul_add", &mace_scatter_mul_add_meta);
    m.impl("mace_scatter_mul_add_with_csr", &mace_scatter_mul_add_with_csr_meta);
}

}  // namespace
