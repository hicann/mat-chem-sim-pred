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
// K1 mace_sc_gen_a（AIV，__global__ __vector__）：A_t [J_PAD, Mc] 生成
//
//   A_t[j, mLocal] = xt[n, i, :] ⊙ z1[n, k, :]   j = i*K1+k, mLocal = (n-node0)*C + c
//   A_t[J+k,  mLocal] = z2[n, k, :]
//   pad 行 [J, J_PAD) 恒零（workspace 零化一次，本核不触碰）
//
// ★ 实测坑（P1 首轮）：broadcast Mul 的 mask 形态在 mask=96 时每 repeat 只写 64
//   lanes（硬件单 repeat 上限 64 fp32，>64 截断 → 每行 [64,96) 洞 —— A_t 33% 零洞，
//   与 chunk 内竞态叠加呈非确定）。改 count 形态逐行 Mul（同 mace_scatter_mul_add
//   先例：count=96 实测正确；372 次/node 指令量 Phase-1 可接受）
//
// 写回：2D DataCopy（J blocks × C*4B，srcStride 0，dstStride (mc−C)*4（mc = tiling.mc
//   = 96×validNodes，tile_merge 起 runtime）；dst 基址 (nLocal*C)*4B —— C*4=384B 与
//   mc*4 均 32B 对齐 ✓（mc=96×n 结构白送，8192 档 dstStride=3,145,344B 类型安全）
// 屏障纪律（neighbor_list / scatter_mul_add 先例）：MTE2_V → V_MTE3 → MTE3_V
// ============================================================================

#include "../../common/mace_symmetric_contraction_tiling.h"
#include "kernel_operator.h"

namespace mace_symmetric_contraction
{

using namespace AscendC;

template <HardEvent EVT>
__aicore__ inline void ScSync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVT));
    SetFlag<EVT>(id);
    WaitFlag<EVT>(id);
}

class MaceScGenAOp
{
   public:
    __aicore__ inline void Init(GM_ADDR xt, GM_ADDR z1, GM_ADDR z2, GM_ADDR aT, GM_ADDR tilingGm)
    {
        const __gm__ MaceScKernelTiling* tl = reinterpret_cast<const __gm__ MaceScKernelTiling*>(tilingGm);
        blockNum_ = tl->blockNum;
        node0_ = tl->node0;
        validNodes_ = tl->validNodes;
        mc_ = tl->mc;  // ★tile_merge：本 chunk A_t 行跨度 = 96×validNodes（满 chunk = 进程 Mc）
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        nodeBegin_ = blockIdx * validNodes_ / blockNum_;
        nodeEnd_ = (blockIdx + 1) * validNodes_ / blockNum_;

        xtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xt),
                              static_cast<uint64_t>(validNodes_) * MACE_SC_D * MACE_SC_C);
        z1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1),
                              static_cast<uint64_t>(validNodes_) * MACE_SC_K1 * MACE_SC_C);
        z2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2),
                              static_cast<uint64_t>(validNodes_) * MACE_SC_K2 * MACE_SC_C);
        aTGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aT), static_cast<uint64_t>(MACE_SC_J_PAD) * mc_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> xtN = bufXt_.Get<float>();
        LocalTensor<float> z1N = bufZ1_.Get<float>();
        LocalTensor<float> z2N = bufZ2_.Get<float>();
        LocalTensor<float> atN = bufAt_.Get<float>();
        DataCopyPadExtParams<float> padKeep{false, 0, 0, 0.0f};

        for (uint32_t n = nodeBegin_; n < nodeEnd_; ++n)
        {
            const uint64_t nOff = static_cast<uint64_t>(n);
            DataCopyPad(
                xtN, xtGm_[nOff * MACE_SC_D * MACE_SC_C],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(MACE_SC_D * MACE_SC_C * 4), 0, 0, 0),
                padKeep);
            DataCopyPad(
                z1N, z1Gm_[nOff * MACE_SC_K1 * MACE_SC_C],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(MACE_SC_K1 * MACE_SC_C * 4), 0, 0, 0),
                padKeep);
            DataCopyPad(
                z2N, z2Gm_[nOff * MACE_SC_K2 * MACE_SC_C],
                DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(MACE_SC_K2 * MACE_SC_C * 4), 0, 0, 0),
                padKeep);
            ScSync<HardEvent::MTE2_V>();

            // cubic：A_t 行 j = i*K1+k ← z1[k, :] ⊙ xt[i, :]（count 形态）
            for (uint32_t j = 0; j < MACE_SC_D * MACE_SC_K1; ++j)
            {
                Mul(atN[j * MACE_SC_C], z1N[(j % MACE_SC_K1) * MACE_SC_C], xtN[(j / MACE_SC_K1) * MACE_SC_C],
                    MACE_SC_C);
            }
            // quadratic：A_t 尾 4 行 [D*K1, D*K1+K2) ← z2（★ 首版坑：写成 J*C 越界）
            for (uint32_t k = 0; k < MACE_SC_K2; ++k)
            {
                Adds(atN[(MACE_SC_D * MACE_SC_K1 + k) * MACE_SC_C], z2N[k * MACE_SC_C], 0.0f, MACE_SC_C);
            }
            PipeBarrier<PIPE_V>();
            // ---- V 消费完成 → 允许下一节点的 MTE2 覆写 xtN/z1N/z2N（K3 同款实测坑）----
            ScSync<HardEvent::V_MTE2>();
            ScSync<HardEvent::V_MTE3>();

            // 写回 A_t 列段 [nLocal*C, nLocal*C + C)（chunk 局部 m；GM dst 3 参
            // DataCopyPad 形态 = UB→GM 2D 拷贝，srcStride/dstStride 生效）
            // ★tile_merge：dstStride = (mc_ − C)*4 —— 行 j 落于 j*mc_ + m，
            //   mc_ = 96×validNodes 与该 chunk 的 cube.M 相等（H1 等式：ND isTrans
            //   A 读取行 stride ≡ cube.M ≡ K1 写入 stride）
            DataCopyPad(aTGm_[static_cast<uint64_t>(n) * MACE_SC_C], atN,
                        DataCopyExtParams(static_cast<uint16_t>(MACE_SC_J),      // J 行
                                          static_cast<uint32_t>(MACE_SC_C * 4),  // 384B/行
                                          0,                                     // src 行相邻
                                          static_cast<uint32_t>((mc_ - MACE_SC_C) * 4), 0));
            ScSync<HardEvent::MTE3_V>();
        }
    }

   private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(bufXt_, MACE_SC_D * MACE_SC_C * sizeof(float));   // 6KB
        pipe_.InitBuffer(bufZ1_, MACE_SC_K1 * MACE_SC_C * sizeof(float));  // 8.6KB
        pipe_.InitBuffer(bufZ2_, MACE_SC_K2 * MACE_SC_C * sizeof(float));  // 1.5KB
        pipe_.InitBuffer(bufAt_, MACE_SC_J * MACE_SC_C * sizeof(float));   // 143KB
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> bufXt_;
    TBuf<TPosition::VECCALC> bufZ1_;
    TBuf<TPosition::VECCALC> bufZ2_;
    TBuf<TPosition::VECCALC> bufAt_;
    GlobalTensor<float> xtGm_, z1Gm_, z2Gm_, aTGm_;
    uint32_t blockNum_ = 1;
    uint32_t node0_ = 0;
    uint32_t validNodes_ = 0;
    uint32_t mc_ = 0;  // ★tile_merge：本 chunk A_t 行跨度（tiling 驱动）
    uint32_t nodeBegin_ = 0;
    uint32_t nodeEnd_ = 0;
};

}  // namespace mace_symmetric_contraction
