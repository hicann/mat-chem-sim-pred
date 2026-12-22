/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and
 * conditions of CANN Open Software License Agreement Version 2.0 (the "License").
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

// [契约] docs/DESIGN.md §3（op 签名以本 m.def 为准）
//   只做 forward；反传仍由 ScFusedFn.backward 三级分发（mace_sc_bwd 优先），零改动
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mace_sc_sparse_cg(Tensor x, Tensor xt, Tensor xtm, Tensor z1, Tensor z2, Tensor z3, "
        "Tensor u1, Tensor tabf_j, Tensor tabf_v, Tensor tabf_w, Tensor tabf_val) -> Tensor");
}

// NPU 实现（PrivateUse1）
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mace_sc_sparse_cg", TORCH_FN(ascend_kernel::mace_sc_sparse_cg_torch));
}

// Meta backend：形状/dtype 推导（SymInt N）
at::Tensor mace_sc_sparse_cg_meta(const at::Tensor& x, const at::Tensor& xt, const at::Tensor& xtm,
                                  const at::Tensor& z1, const at::Tensor& z2, const at::Tensor& z3,
                                  const at::Tensor& u1, const at::Tensor& tabf_j, const at::Tensor& tabf_v,
                                  const at::Tensor& tabf_w, const at::Tensor& tabf_val)
{
    (void)xt;
    (void)xtm;
    (void)z1;
    (void)z2;
    (void)z3;
    (void)u1;
    (void)tabf_j;
    (void)tabf_v;
    (void)tabf_w;
    (void)tabf_val;
    return at::empty_symint({x.sym_size(0), x.sym_size(1)}, x.options());
}

TORCH_LIBRARY_IMPL(npu, Meta, m) { m.impl("mace_sc_sparse_cg", &mace_sc_sparse_cg_meta); }

}  // namespace
