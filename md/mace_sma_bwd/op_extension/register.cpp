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

// [契约] TRIAGE §0 / DESIGN §2.1（mace_scatter_mul_add 前向的 adjoint；前向 op 零改动）
//   输入: grad_out [N,1536] f32（= dL/dout，receiver 行）/ node_feats [N,96] /
//         edge_attrs [E,16] / tp_weights [E,384] / edge_index [2,E] i64|i32
//   可选 CSR 三元组（all-or-none，必须为 mace_scatter_mul_add 对同一 edge_index 的
//   产出；缺省 → host 自建）: csr_offsets [N+1] i32 / csr_e [E] i32 / csr_snd [E] i32
//   输出: (grad_node_feats [N,96], grad_tp_weights [E,384], grad_edge_attrs [E,16]) f32
//   内部（M3 收口后不外露）: gxe [E,96] GM 中间量（B1→B2 同 stream）
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mace_sma_bwd(Tensor grad_out, Tensor node_feats, Tensor edge_attrs, Tensor tp_weights, "
        "Tensor edge_index, Tensor? csr_offsets=None, Tensor? csr_e=None, Tensor? csr_snd=None) "
        "-> (Tensor grad_node_feats, Tensor grad_tp_weights, Tensor grad_edge_attrs)");
}

// NPU 实现（PrivateUse1）
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) { m.impl("mace_sma_bwd", TORCH_FN(ascend_kernel::mace_sma_bwd_torch)); }

// Meta backend：形状/dtype 推导（SymInt；CSR 可选参数仅透传 nullopt）
std::tuple<at::Tensor, at::Tensor, at::Tensor> mace_sma_bwd_meta(
    const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
    const at::Tensor& tp_weights, const at::Tensor& edge_index, const std::optional<at::Tensor>& csr_offsets,
    const std::optional<at::Tensor>& csr_e, const std::optional<at::Tensor>& csr_snd)
{
    (void)grad_out;
    (void)edge_index;
    (void)csr_offsets;
    (void)csr_e;
    (void)csr_snd;
    const c10::SymInt n = node_feats.sym_size(0);
    const c10::SymInt e = edge_attrs.sym_size(0);
    return {at::empty_symint({n, 96}, node_feats.options()), at::empty_symint({e, 384}, node_feats.options()),
            at::empty_symint({e, 16}, node_feats.options())};
}

TORCH_LIBRARY_IMPL(npu, Meta, m) { m.impl("mace_sma_bwd", &mace_sma_bwd_meta); }

}  // namespace
