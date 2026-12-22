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
// K3' mace_sc_tail2（AIV，__global__ __vector__）：out = Σ_w out2⊙xtm[w] + z3·(u1·x)
//
//   s[m]    = Σ_w out2[w, m]·xtm[w, m]        （① 原位 Mul + ② log-tree 15 Add）
//   u1x[m]  = Σ_v x[m, v]·u1[v]               （③④ 行组滚动——现尾段④逐 API 同形）
//   out[m]  = s[m] + z3[m]·u1x[m]             （⑤）
//   （m 为 chunk 局部；out2/xtm/x/z3/out 的 GM 指针由 host 按 chunk 偏移传入）
//
// WALKTHROUGH F1/F5/F6 落实（Design Review 勘误后策略——字面 [16,VT]+[VT,16] 装配
// 271KB 超 192KB 物理 UB，不可照 DESIGN §5.2 原伪码装配）:
//   ① tmp 并非独立 [16,VT]——原位 Mul 进 out2（out2 之后不再读原值，元素级安全）
//   ③④ ux 并非独立 [VT,16]——行组滚动 gRows=32：ux [32,16] 滚动 buf + x 按行组
//      DataCopyPad（单块 2KB，回 MTE 单块先例域）；repeatTime=32 ≤ uint8、AR
//      第一维 ≤ [32,16] —— 与现尾段④完全同参数域（F5"原样同形"才成立）
//   x 单块 48KB（VT=768）超 32KB 保守线 → 行组拷贝天然化解（F6）
//   UB（VT=768）：out2 48K + xtm 48K + z3/u1x/lin/out 12K + xG/ux 4K + red 16K
//     + u1 0.06K ≈ 128.1K ≤ 176KB ✓（VT=1024: 164K ✓）
//
// 屏障纪律：MTE2_V / V_MTE2（行组 xG 覆写守卫）/ V_MTE3 / MTE3_V；Pipe_V 依赖链
//   间保守 PipeBarrier（现尾段"滞后一个行组"实测坑纪律）。
// ② log-tree 15 Add（纯连续宽 Add，R3 P0 探针项——单测即验证）。
// ============================================================================

#include "kernel_operator.h"
#include "lib/reduce/reduce.h"
#include "mace_sc_sparse_cg_device_utils.h"
#include "mace_sc_sparse_cg_tiling.h"

namespace mace_sc_sparse_cg
{

using namespace AscendC;

class MaceScTail2Op
{
   public:
    __aicore__ inline void Init(GM_ADDR out2, GM_ADDR xtm, GM_ADDR x, GM_ADDR z3, GM_ADDR u1, GM_ADDR out,
                                GM_ADDR tilingGm)
    {
        const __gm__ MaceScgKernelTiling* tl = reinterpret_cast<const __gm__ MaceScgKernelTiling*>(tilingGm);
        blockNum_ = tl->base.blockNum;
        validNodes_ = tl->base.validNodes;
        mc_ = tl->base.mc;     // 本 chunk out2 行跨度 = 96×validNodes（与 K2' 写出一致）
        mTotal_ = tl->mTotal;  // xtm 全局行跨度 M = N*96
        vt_ = tl->vt;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        nodeBegin_ = blockIdx * validNodes_ / blockNum_;
        nodeEnd_ = (blockIdx + 1) * validNodes_ / blockNum_;

        out2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out2), static_cast<uint64_t>(MACE_SC_D) * mc_);
        xtmGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xtm), static_cast<uint64_t>(MACE_SC_D) * mTotal_);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x),
                             static_cast<uint64_t>(validNodes_) * MACE_SC_C * MACE_SC_D);
        z3Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z3), static_cast<uint64_t>(validNodes_) * MACE_SC_C);
        u1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u1), MACE_SC_D);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), static_cast<uint64_t>(validNodes_) * MACE_SC_C);

        InitBuffers();

        // u1 常驻 UB（64B，进程内每核一次；现尾段 Init 同款）
        DataCopyPadExtParams<float> padKeep{false, 0, 0, 0.0f};
        DataCopyPad(u1L_, u1Gm_,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(MACE_SC_D * sizeof(float)),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padKeep);
        ScgSync<HardEvent::MTE2_V>();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> out2G = bufOut2_.Get<float>();
        LocalTensor<float> xtmG = bufXtm_.Get<float>();
        LocalTensor<float> z3G = bufZ3_.Get<float>();
        LocalTensor<float> u1xG = bufU1x_.Get<float>();
        LocalTensor<float> lin = bufLin_.Get<float>();
        LocalTensor<float> outG = bufOut_.Get<float>();
        LocalTensor<float> xG = bufX_.Get<float>();
        LocalTensor<float> ux = bufUx_.Get<float>();
        LocalTensor<uint8_t> redTmp = bufRed_.Get<uint8_t>();
        DataCopyPadExtParams<float> padKeep{false, 0, 0, 0.0f};
        const uint32_t mBegin = nodeBegin_ * MACE_SC_C;
        const uint32_t mEnd = nodeEnd_ * MACE_SC_C;
        for (uint32_t m0 = mBegin; m0 < mEnd; m0 += vt_)
        {
            const uint32_t vtCur = ScgMin(vt_, mEnd - m0);
            LoadTailTile(out2G, xtmG, z3G, m0, vtCur, padKeep);
            MultiplyAndReduce(out2G, xtmG, vtCur);
            ComputeLinearTile(u1xG, xG, ux, redTmp, m0, vtCur, padKeep);
            StoreTailTile(out2G, z3G, u1xG, lin, outG, m0, vtCur);
        }
    }

   private:
    __aicore__ inline void LoadTailTile(LocalTensor<float> out2G, LocalTensor<float> xtmG, LocalTensor<float> z3G,
                                        uint32_t m0, uint32_t vtCur, const DataCopyPadExtParams<float>& padKeep)
    {
        ScgSync<HardEvent::V_MTE2>();
        ScgLoad16Rows(out2G, out2Gm_, mc_, m0, vtCur, vt_, padKeep);
        ScgLoad16Rows(xtmG, xtmGm_, mTotal_, m0, vtCur, vt_, padKeep);
        DataCopyPad(z3G, z3Gm_[m0], ScgFloatCopyParams(vtCur), padKeep);
        ScgSync<HardEvent::MTE2_V>();
    }

    __aicore__ inline void MultiplyAndReduce(LocalTensor<float> out2G, LocalTensor<float> xtmG, uint32_t vtCur)
    {
        // In-place products are consumed by the same ordered 16-to-1 addition tree.
        for (uint32_t r = 0; r < MACE_SC_D; ++r)
        {
            Mul(out2G[r * vt_], out2G[r * vt_], xtmG[r * vt_], vtCur);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t half = MACE_SC_D / 2; half >= 1; half >>= 1)
        {
            for (uint32_t w = 0; w < half; ++w)
            {
                Add(out2G[w * vt_], out2G[(2 * w) * vt_], out2G[(2 * w + 1) * vt_], vtCur);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void ComputeLinearTile(LocalTensor<float> u1xG, LocalTensor<float> xG, LocalTensor<float> ux,
                                             LocalTensor<uint8_t> redTmp, uint32_t m0, uint32_t vtCur,
                                             const DataCopyPadExtParams<float>& padKeep)
    {
        for (uint32_t r0 = 0; r0 < vtCur; r0 += MACE_SCG_GROWS)
        {
            const uint32_t gRowsCur = ScgMin(MACE_SCG_GROWS, vtCur - r0);
            ScgSync<HardEvent::V_MTE2>();
            DataCopyPad(xG, xGm_[static_cast<uint64_t>(m0 + r0) * MACE_SC_D], ScgFloatCopyParams(gRowsCur * MACE_SC_D),
                        padKeep);
            ScgSync<HardEvent::MTE2_V>();
            Mul(ux, xG, u1L_, MACE_SC_D, static_cast<uint8_t>(gRowsCur),
                BinaryRepeatParams(1, 1, 1, MACE_SC_D / 8, MACE_SC_D / 8, 0));
            PipeBarrier<PIPE_V>();
            uint32_t srcShape[2] = {gRowsCur, MACE_SC_D};
            ReduceSum<float, Pattern::Reduce::AR, false>(u1xG[r0], ux, redTmp, srcShape, true);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void StoreTailTile(LocalTensor<float> out2G, LocalTensor<float> z3G, LocalTensor<float> u1xG,
                                         LocalTensor<float> lin, LocalTensor<float> outG, uint32_t m0, uint32_t vtCur)
    {
        Mul(lin, z3G, u1xG, vtCur);
        PipeBarrier<PIPE_V>();
        Add(outG, out2G[0], lin, vtCur);
        PipeBarrier<PIPE_V>();
        ScgSync<HardEvent::V_MTE3>();
        DataCopyPad(outGm_[m0], outG, ScgFloatCopyParams(vtCur));
        ScgSync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t rowV = vt_ * sizeof(float);
        pipe_.InitBuffer(bufOut2_, MACE_SC_D * rowV);  // 16 行 × vt
        pipe_.InitBuffer(bufXtm_, MACE_SC_D * rowV);   // 16 行 × vt
        pipe_.InitBuffer(bufZ3_, rowV);
        pipe_.InitBuffer(bufU1x_, rowV);
        pipe_.InitBuffer(bufLin_, rowV);
        pipe_.InitBuffer(bufOut_, rowV);
        pipe_.InitBuffer(bufX_, MACE_SCG_GROWS * MACE_SC_D * sizeof(float));   // [32,16] 滚动
        pipe_.InitBuffer(bufUx_, MACE_SCG_GROWS * MACE_SC_D * sizeof(float));  // [32,16] 滚动
        pipe_.InitBuffer(bufU1_, MACE_SC_D * sizeof(float));
        pipe_.InitBuffer(bufRed_, 16384);  // AR reduce tmp（先例）
        u1L_ = bufU1_.Get<float>();
    }

    TPipe pipe_;
    uint32_t blockNum_ = 1;
    uint32_t validNodes_ = 0;
    uint32_t mc_ = 0;
    uint32_t mTotal_ = 0;
    uint32_t vt_ = MACE_SCG_VT_DEFAULT;
    uint32_t nodeBegin_ = 0;
    uint32_t nodeEnd_ = 0;

    GlobalTensor<float> out2Gm_, xtmGm_, xGm_, z3Gm_, u1Gm_, outGm_;

    TBuf<TPosition::VECCALC> bufOut2_, bufXtm_, bufZ3_, bufU1x_, bufLin_, bufOut_;
    TBuf<TPosition::VECCALC> bufX_, bufUx_, bufU1_, bufRed_;
    LocalTensor<float> u1L_;
};

}  // namespace mace_sc_sparse_cg

// K3' 单 launch（out [N,96] 尾段产出）。chunk 内 K2'→K3' 同 stream 串行（Phase-1
// chunk 流水契约：out2 经 GM 交接）；核内无跨核依赖、无 atomic。
