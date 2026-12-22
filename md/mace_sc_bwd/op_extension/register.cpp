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

// [契约] TRIAGE §0 / DESIGN §2.3/§3（SymmetricContraction 稀疏直算反传；Phase-1 前向
//   op 零改动——bwd 所需 go/x/z1/z2/z3/u1 全部在 ScFusedFn.forward 已保存，out2/c3
//   由稀疏链在反传内重算）
//   输入: grad_out [N,96] f32 / x [N,96,16] / z1 [N,23,96] / z2 [N,4,96] / z3 [N,96] /
//         u1 [16]（自然布局；输入转置在 op 内部完成）
//         nnz 表（golden builder k 主序、pad8）: tab_j/tab_p i32、tab_v f32 [P]；
//         tab2_k i32/tab2_p i32/tab2_v f32 [P2]（P' = pad8 后长度，pad 项 val=0 零贡献）
//   输出: gxt [16, N*96]（(v, m) 行主序，m = n*96+c）→ 集成层
//         view(16,N,96).permute(1,2,0).contiguous() 回 grad_x [N,96,16]
//   内部（不外露）: T2/T3 [16, M] GM 中间量（K_A→K_B 同 stream 串行交接）
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mace_sc_bwd(Tensor grad_out, Tensor x, Tensor z1, Tensor z2, Tensor z3, Tensor u1, "
        "Tensor tab_j, Tensor tab_p, Tensor tab_v, Tensor tab2_k, Tensor tab2_p, Tensor tab2_v) "
        "-> Tensor gxt");
}

// NPU 实现（PrivateUse1）
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) { m.impl("mace_sc_bwd", TORCH_FN(ascend_kernel::mace_sc_bwd_torch)); }

// Meta backend：形状/dtype 推导（SymInt N——DESIGN §3）
at::Tensor mace_sc_bwd_meta(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& z1, const at::Tensor& z2,
                            const at::Tensor& z3, const at::Tensor& u1, const at::Tensor& tab_j,
                            const at::Tensor& tab_p, const at::Tensor& tab_v, const at::Tensor& tab2_k,
                            const at::Tensor& tab2_p, const at::Tensor& tab2_v)
{
    (void)grad_out;
    (void)z1;
    (void)z2;
    (void)z3;
    (void)u1;
    (void)tab_j;
    (void)tab_p;
    (void)tab_v;
    (void)tab2_k;
    (void)tab2_p;
    (void)tab2_v;
    const c10::SymInt n = x.sym_size(0);
    return at::empty_symint({16, n * 96}, x.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m) { m.impl("mace_sc_bwd", &mace_sc_bwd_meta); }

}  // namespace
