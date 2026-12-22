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
// mace_symmetric_contraction — 共享常量与 Tiling 结构（direct-invoke，DAV_2201）
//
// 数学契约（TRIAGE §0 / DESIGN §2，golden 已对拍）:
//   out[n,c] = Σ_{w,v,i,k} x[n,c,i]·z1[n,k,c]·U3[w,v,i,k]     (cubic, GEMM 主体)
//            + Σ_{w,v,k}     z2[n,k,c]·U2[w,v,k]               (quadratic, 并入 GEMM)
//            + Σ_v            u1[v]·z3[n,c]·x[n,c,v]           (linear, K3 尾段)
//
// 三 kernel 流水（DESIGN §4/§5，MIX 禁用 → AIV/AIC 分离）:
//   K1 mace_sc_gen_a  (AIV): xt/z1/z2 → A_t [J_PAD, Mc] workspace（K-major）
//   K2 mace_sc_mm     (AIC): c2 [Mc, 256] = A_t^T · B_ext [J_PAD, 256]（Cube Matmul）
//   K3 mace_sc_tail   (AIV): c2 × x + u1·z3 → out
//
// 形状常量（MACE-OFF23_small checkpoint 实测锁定，H2 Phase-1 包络）:
//   D=16, K1=23, K2=4, C=96 → J=372；J_PAD=384（GEMM K 16 对齐，B_ext 尾 12 行零填充，
//   零贡献恒 0 —— 数学严格等价）；A_t pad 行 [372,384) workspace 零化一次后永零。
//
// ★ launch 契约（P0 探针定案，probe/ 目录证据；tile_merge 后契约 4 升级）:
//   - tiling / workspace / B_ext 全部进程级持久（eager launch 异步，局部 tensor 释放后
//     caching allocator 复用会踩掉 kernel 未读的 tiling）
//   - tiling H2D 用 aclrtMemcpyAsync 走当前流（同步 memcpy 脱离 stream 次序会与
//     allocator 复用块的 pending 写竞争）
//   - AIC/AIV eager launch 遵守 stream 次序（AIV 写 → AIC 读 chain 实测逐位一致）
//     → chunk 循环 K1→K2→K3 无需任何 device sync
//   - [tile_merge] k13Tiling 批量 buffer 与尾 tiling 缓存为进程级持久 + **按需增长**
//     （H2 修法：增长 = 替换分配（B_ext cat 同款先例），host staging 数组随容量同步
//     增长且持久（async memcpy 源存活契约））
//   - [tile_merge] 尾 chunk 动态 M GEMM：尾 tiling = 主 cube tiling 拷贝仅 patch
//     M/mTotalCnt/totalBlock/blockDim（K/N/singleCore* 零变化 → k 累加序不变）；
//     尾 chunk A_t 紧凑写入（stride = 96×validNodes，与 cube.M 相等 —— H1 等式）
//
// 硬限制口径（TRIAGE §5 + 兄弟算子 mace_scatter_mul_add 实测）:
//   - 单次向量算术 ≤ 1024 fp32 lanes（4096B）；repeat 形式 mask×repeatTime 同口径
//   - DataCopyPad blockLen 单位 = 字节；本核块 ≤ 32KB（neighbor_list 先例 49KB 通过）
//   - 禁标量 GM 读（aclnn 产物 S-pipe 读不稳定）；UB 标量 GetValue 可用
//   - UB 预算 ≤ 176KB（禁 SetLocalWorkspace）；TPipe InitBuffer
// ============================================================================

#pragma once

#include <cstdint>

// ---- 形状常量（Phase-1 锁定：仅 MACE-OFF23_small 形态，超界由 torch 层 TORCH_CHECK 拒绝） ----
constexpr uint32_t MACE_SC_D = 16;                                   // coupling 空间维（irreps 0e+1o+2e+3o）
constexpr uint32_t MACE_SC_K1 = 23;                                  // cubic 收缩通道
constexpr uint32_t MACE_SC_K2 = 4;                                   // quadratic 收缩通道
constexpr uint32_t MACE_SC_C = 96;                                   // 节点特征通道（mul_ir C）
constexpr uint32_t MACE_SC_J = MACE_SC_D * MACE_SC_K1 + MACE_SC_K2;  // 372（A_t 有效行）
constexpr uint32_t MACE_SC_J_PAD = 384;                              // GEMM K（16 对齐，尾 12 行零）
constexpr uint32_t MACE_SC_NCOL = MACE_SC_D * MACE_SC_D;             // 256（GEMM N = w*D+v）
// ---- chunk 粒度（tile_merge：runtime 化）----
//   MACE_SC_MC_NODES：Phase-1 编译期值（512），现为历史文档——kernel 三处 Mc 引用已全部
//     tiling 驱动；真实粒度 = CANNBOT_SC_MCNODES env / 默认值（MACE_SC_MC_NODES_DEFAULT，
//     Mc-sweep 冻结，见 mace_sc_tile_merge/docs/DESIGN.md §5.4）
constexpr uint32_t MACE_SC_MC_NODES = 512;                     // [历史] Phase-1 编译期粒度
constexpr uint32_t MACE_SC_MC_NODES_DEFAULT = 2048;            // runtime 默认（sweep 冻结点）
constexpr uint32_t MACE_SC_MC_NODES_MIN = 128;                 // env clamp 下界（gate B 实测端点）
constexpr uint32_t MACE_SC_MC_NODES_MAX = 8192;                // env clamp 上界（8192 档：A_t+c2 ~2.0GB）
constexpr uint32_t MACE_SC_MC = MACE_SC_C * MACE_SC_MC_NODES;  // [历史] Phase-1 Mc（=49152）

// ---- 向量口径 ----
constexpr uint32_t MACE_SC_VEC_MAX_LANES = 1024;  // fp32 单次向量算术上限
constexpr uint32_t MACE_SC_K1_MUL_BATCH = 8;      // K1 每 Mul 的 k 批数（8×96=768 ≤1024 ✓）
constexpr uint32_t MACE_SC_K3_ROWS = 32;          // K3 行组（32×256=8KB c2 组）
constexpr uint32_t MACE_SC_COPY_BLOCK = 8192;     // MTE2 单块字节上限（保守）

// ---- K1/K3 tiling（每 chunk 一条，批量 staging 后一次 async H2D 上传）----
// ★ tile_merge / WALKTHROUGH Q-H1 修法：mc = **本 chunk 的 A_t 行跨度 = 96×validNodes**
//   （满 chunk = 96×mcNodes = 进程 Mc；尾 chunk = 尾 M）。K2 cube.M 与之恒相等 →
//   ND+isTrans 的 A 读取行 stride（≡ cube.M）与 K1 写入 stride 对**所有** chunk 成立
//   ——Phase-1 隐含等式的 runtime 化推广，无特判。
struct MaceScKernelTiling
{
    uint32_t blockNum;    // AIV 核数
    uint32_t node0;       // chunk 首节点（全局；kernel 不使用，host 指针已偏移）
    uint32_t validNodes;  // 本 chunk 有效节点数（尾 chunk < MC_NODES）
    uint32_t mc;          // 本 chunk A_t 行跨度 = 96×validNodes（= 该 chunk 的 cube.M）
    uint32_t pad0;        // 显式补齐（sizeof = 24B，8B 对齐口径）
    uint32_t pad1;
};
static_assert(sizeof(MaceScKernelTiling) == 24, "MaceScTilingData must stay 24B (8B-aligned H2D unit)");

// ---- K2 cube tiling 布局（GM buffer，kernel LoadTilingFromGM 到 stack）----
//   [0, 200) 字节：AscendC::tiling::TCubeTiling（实测 sizeof=200 / 50 int32，
//   align=4；torch.cpp 有 static_assert 防漂移）
//   +200: mTotalCnt, nTotalCnt, totalBlock, blockDim（各 int32）
constexpr uint32_t MACE_SC_CUBE_TILING_BYTES = 200;
constexpr uint32_t MACE_SC_CUBE_TILING_INTS = MACE_SC_CUBE_TILING_BYTES / 4;  // 50
constexpr uint32_t MACE_SC_CUBE_EXTRA_INTS = 4;
