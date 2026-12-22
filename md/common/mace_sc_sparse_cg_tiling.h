/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and
 * conditions of CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// mace_sc_sparse_cg — 共享常量与 Tiling 结构（direct-invoke，DAV_2201 / AIV-only）
//
// 数学契约（DESIGN §2，与 tests/golden_torch.py 同链结构——j 主序 nnz 表稀疏直算）:
//   [K1 gen_a 原样]   A_t[j, m] = xt[n,i,:]⊙z1[n,k,:]  (j=i*23+k) | z2[n,j-368,:]
//   [K2' sparse_mm]   out2[w, m] = Σ_e val_e·A_t[j_e, m]·xtm[v_e, m]   （nnz 表逐项
//                      Mul+Axpy；等价 c2[m,(w,v)] = Σ_j A_t·B_ext[j,(w,v)] 的折叠，
//                      零元贡献恒 0 —— 与 Phase-1 GEMM 链数学恒等，差异纯 fp32 重排序）
//   [K3' tail2]       out[m] = Σ_w out2[w,m]·xtm[w,m] + z3[m]·Σ_v u1[v]·x[m,v]
//
// 架构（DESIGN §4/§5；WALKTHROUGH F1-F7 勘误落实）:
//   - K1  mace_sc_gen_a     （AIV，Phase-1 源文件字节级拷入零改动——PROVENANCE 见
//     op_kernel/PROVENANCE.md sha256 锚定；A_t [384, mc] workspace 布局/屏障全不变）
//   - K2' mace_sc_sparse_mm （AIV，新：j 主序表 + A_t 行流式 + xtm 16 行驻 UB +
//     out2 [16, VT] 累加 + Mul+Axpy —— b kernel 生产同构形态）
//   - K3' mace_sc_tail2     （AIV，新：① 原位 Mul 进 out2（F1）+ ② log-tree 15 Add
//     + ③④ 行组滚动 gRows=32（F5：回到现尾段 [32,16] Mul / AR-reduce 先例参数域）
//     + ⑤ lin/out —— x 按行组 DataCopyPad ≤2KB（F6：回 MTE 单块先例域））
//   - 零 Cube、零 MIX、无 atomic；三核同 chunk 节点分区（m 段互斥、写不相交）
//
// 硬限制口径（4096B 字节口径——WALKTHROUGH F2 勘误；本核族实测）:
//   - 单次向量算术 count ≤ 4096B（fp32 ≤ 1024 lanes）；repeat 形式 mask×repeatTime
//     同口径。VT=1024 恰踩边界 → 默认 768（3072B，≤ b kernel 896 生产先例）；
//     VT=1024 档仅 P2 扫描启用且必须带 op-vs-golden 正确性陪跑（F2 纪律）
//   - DataCopyPad blockLen 单位 = 字节；本核数据块 ≤ 3072B（VT=768 档）≤ 32KB
//     保守线；表载入 ≤ 4096B（P_MAX=1024 × 4B）✓
//   - LocalTensor operator[] 是元素偏移：行寻址一律 r*VT / r*mc 显式乘宽度
//   - 表拷贝 pad 至 8 元素倍数（353→376，32B 对齐；pad 项 val=0 零贡献）
//   - 表守卫与 UB 静态上限对齐（F7）：MACE_SCG_P_MAX = 1024 = host 守卫上限
//     （表 + codeA 按 P_MAX 计 20KB，不按 P'=376 计 8KB）
//   - UB 预算（VT=768，含 redTmp 16KB 与 u1）:
//       K2'  xtm 48K + out2 48K + atRow 3K + tmp 3K + 表/code 20K = 122K ≤ 176KB ✓
//       K3'  out2 48K + xtm 48K + z3/u1x/lin/out 12K + xG/ux 4K + red 16K + u1
//            ≈ 128.1K ≤ 176KB ✓（VT=1024: 164K ✓ 仍在线内，正确性另陪跑）
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include "mace_symmetric_contraction_tiling.h"  // D/K1/K2/C/J/J_PAD 常量 + MaceScKernelTiling（K1 拷贝基准）

#define MACE_SCG_TILING_DATA_FIELDS              \
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);   \
    TILING_DATA_FIELD_DEF(uint32_t, node0);      \
    TILING_DATA_FIELD_DEF(uint32_t, validNodes); \
    TILING_DATA_FIELD_DEF(uint32_t, mc);         \
    TILING_DATA_FIELD_DEF(uint32_t, pad0);       \
    TILING_DATA_FIELD_DEF(uint32_t, pad1);       \
    TILING_DATA_FIELD_DEF(uint32_t, mTotal);     \
    TILING_DATA_FIELD_DEF(uint32_t, pPad);       \
    TILING_DATA_FIELD_DEF(uint32_t, vt);         \
    TILING_DATA_FIELD_DEF(uint32_t, pad2)

namespace mace_sc_sparse_cg
{

// ---- nnz 表容量（F7：与 host 守卫 TABLE_MAX_NNZ=1024 对齐，b kernel 同款纪律） ----
constexpr uint32_t MACE_SCG_P_MAX = 1024;  // 表长上限（pad8 后，含零贡献尾）

// ---- VT 子 tile 宽（DESIGN §5.0；env CANNBOT_SCG_VT，候选 512/768/1024） ----
//   8 元素倍数（32B dst 对齐）+ ≤1024（4096B repeat 口径）；默认 768（F2 安全档）
constexpr uint32_t MACE_SCG_VT_DEFAULT = 768;
constexpr uint32_t MACE_SCG_VT_MIN = 128;
constexpr uint32_t MACE_SCG_VT_MAX = 1024;

// ---- K3' 行组（③④ 滚动粒度；现尾段④先例参数域：Mul repeatTime≤32、AR [32,16]）----
constexpr uint32_t MACE_SCG_GROWS = 32;

// ---- 表解码打包（Init 每核一次；F8：tabf_j/v/w host 已解码 → 仅移位打包零 div）----
//   code = j(9b: j<384) | w(4b)<<9 | v(4b)<<13  （17 bit，int32 安全）
constexpr uint32_t MACE_SCG_CODE_J_MASK = 511;
constexpr uint32_t MACE_SCG_CODE_W_SHIFT = 9;
constexpr uint32_t MACE_SCG_CODE_V_SHIFT = 13;

// ---------------------------------------------------------------------------
// Tiling 数据结构（host 以 aclrtMemcpyAsync H2D 批量下发；三核共用一份）
//   前 24B 与 MaceScKernelTiling 布局兼容（K1 gen_a 拷贝件以
//   reinterpret_cast<MaceScKernelTiling*> 读取——嵌入 struct 保证偏移一致）；
//   K2'/K3' 追加 mTotal（xtm 行跨度）/ pPad（表长）/ vt（子 tile 宽）。
//   pPad = pad8 后表长（kernel 按全长遍历——pad 项 val=0 零贡献，b kernel 同款）。
// ---------------------------------------------------------------------------
struct MaceScgKernelTiling
{
    MaceScKernelTiling base;  // blockNum/node0/validNodes/mc/pad0/pad1（K1 契约原样）
    uint32_t mTotal;          // M = N*96（xtm 全局行跨度；恒 ≡0 mod 8）
    uint32_t pPad;            // 合并 j 主序表长（pad8 后；8 ≤ pPad ≤ 1024）
    uint32_t vt;              // VT 子 tile 宽（8 倍数；VT ≤ 1024）
    uint32_t pad2;            // 显式补齐 40B（8B 对齐 H2D 单元）
};
static_assert(sizeof(MaceScgKernelTiling) == 40, "MaceScgKernelTiling must stay 40B (8B-aligned)");
static_assert(offsetof(MaceScgKernelTiling, mTotal) == 24, "K2'/K3' 扩展字段须从 24B 起（K1 兼容区之后）");

}  // namespace mace_sc_sparse_cg
