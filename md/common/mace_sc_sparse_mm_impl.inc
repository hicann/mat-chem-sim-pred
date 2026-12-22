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
// K2' mace_sc_sparse_mm（AIV，__global__ __vector__）：out2 = Σ_e val_e·A_t[j_e]⊙xtm[v_e]
//
//   out2[w, mLocal] = Σ_e val_e · A_t[j_e, mLocal] · xtm[v_e, globalM]
//   （j 主序 nnz 表逐项 Mul+Axpy；u3p 353 项 + u2p 16 项全并入；等价 Phase-1
//     c2[m,(w,v)] = Σ_j A_t[j,m]·B_ext[j,(w,v)] 与 out2[m,w]=Σ_v c2·x[m,v] 的折叠
//     —— 零元贡献恒 0，数学严格等价，差异纯 fp32 重排序）
//
// per chunk、per core（节点分区——与 gen_a 同式，m 段互斥 ⇒ out2 列段互不相交）、
// per VT 子 tile（m0 从 nodeBegin*96 起步进 vt；vtCur 恒 8 倍数 ⇒ 32B 全对齐）:
//   载入 xtm [16, vtCur]（16 次 MTE2，行 r 基址 (r*mTotal + m0)×4 —— host 已按
//     chunk 偏移传入 xtm 指针，行内列即 chunk 局部 m）
//   表载入：Init 每核一次（MTE2，pad8 长度）→ MTE2_S 屏障（F3）→ 标量解码
//     (j,w,v) → codeA int32 打包（F8：零 div，纯移位）
//   out2 [16, vtCur] 清零（16 次 Duplicate）
//   for e in [0, pPad)：                    # j 主序 ⇒ A_t 行流式（103 消费行）
//       if j != cur_j：V_MTE2 → MTE2 载 A_t[j, m0..+vtCur] → MTE2_V
//       Mul (tmp, atRow, xtm[v*VT], vtCur)  # b kernel: Mul(tmp, xtm[i], z1row) 同构
//       Axpy(out2[w*VT], tmp, val, vtCur)   # b kernel: Axpy(out2[w*mc_], tmp, val, mc) 同构
//   写出 out2 [16, vtCur] → GM out2 [16, mc] 列段（16 次 MTE3）
//
// 屏障纪律（b kernel §5.4 全套 + F3 补 MTE2_S）:
//   V_MTE2（V 消费完→允许覆写 xtm/atRow）/ MTE2_V（载入→V 消费）/ MTE2_S（表→S 解码）
//   / V_MTE3 / MTE3_V；Pipe_V 依赖链间保守 PipeBarrier。
// 确定性：host 固定 j 主序表 + 节点分区互斥列段 + 核内顺序 Axpy + 无 atomic
//   + 固定 tiling → 同输入同输出逐位（b kernel 同纪律）。
// A_t 只读 103 个消费行（gen_a 仍写满 372 行——任务书 pin；未消费行属 gen_a 侧预算）。
// ============================================================================

#include "kernel_operator.h"
#include "mace_sc_sparse_cg_device_utils.h"
#include "mace_sc_sparse_cg_tiling.h"

namespace mace_sc_sparse_cg
{

using namespace AscendC;

class MaceScSparseMmOp
{
   public:
    __aicore__ inline void Init(GM_ADDR aT, GM_ADDR xtm, GM_ADDR out2, GM_ADDR tabJ, GM_ADDR tabV, GM_ADDR tabW,
                                GM_ADDR tabVal, GM_ADDR tilingGm)
    {
        const __gm__ MaceScgKernelTiling* tl = reinterpret_cast<const __gm__ MaceScgKernelTiling*>(tilingGm);
        blockNum_ = tl->base.blockNum;
        validNodes_ = tl->base.validNodes;
        mc_ = tl->base.mc;     // 本 chunk A_t/out2 行跨度 = 96×validNodes（tiling 驱动）
        mTotal_ = tl->mTotal;  // xtm 全局行跨度 M = N*96
        p_ = tl->pPad;         // 表长（pad8 后；pad 项 val=0 零贡献）
        vt_ = tl->vt;          // VT 子 tile 宽（8 倍数 ≤ 1024）
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        nodeBegin_ = blockIdx * validNodes_ / blockNum_;
        nodeEnd_ = (blockIdx + 1) * validNodes_ / blockNum_;

        SetGlobalBuffers(aT, xtm, out2, tabJ, tabV, tabW, tabVal);
        InitBuffers();
        LoadTables();
        DecodeTables();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> xtm = bufXtm_.Get<float>();
        LocalTensor<float> out2 = bufOut2_.Get<float>();
        LocalTensor<float> atRow = bufAt_.Get<float>();
        LocalTensor<float> tmp = bufTmp_.Get<float>();
        DataCopyPadExtParams<float> padKeep{false, 0, 0, 0.0f};
        const uint32_t mBegin = nodeBegin_ * MACE_SC_C;
        const uint32_t mEnd = nodeEnd_ * MACE_SC_C;
        for (uint32_t m0 = mBegin; m0 < mEnd; m0 += vt_)
        {
            const uint32_t vtCur = ScgMin(vt_, mEnd - m0);
            LoadXtmTile(xtm, m0, vtCur, padKeep);
            ClearOut2Tile(out2, vtCur);
            AccumulateTile(xtm, out2, atRow, tmp, m0, vtCur, padKeep);
            StoreOut2Tile(out2, m0, vtCur);
        }
    }

   private:
    __aicore__ inline void LoadXtmTile(LocalTensor<float> xtm, uint32_t m0, uint32_t vtCur,
                                       const DataCopyPadExtParams<float>& padKeep)
    {
        // Finish the previous tile's vector reads before overwriting xtm.
        ScgSync<HardEvent::V_MTE2>();
        ScgLoad16Rows(xtm, xtmGm_, mTotal_, m0, vtCur, vt_, padKeep);
        ScgSync<HardEvent::MTE2_V>();
    }

    __aicore__ inline void ClearOut2Tile(LocalTensor<float> out2, uint32_t vtCur)
    {
        for (uint32_t r = 0; r < MACE_SC_D; ++r)
        {
            Duplicate(out2[r * vt_], 0.0f, vtCur);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateTile(LocalTensor<float> xtm, LocalTensor<float> out2, LocalTensor<float> atRow,
                                          LocalTensor<float> tmp, uint32_t m0, uint32_t vtCur,
                                          const DataCopyPadExtParams<float>& padKeep)
    {
        // The j-major table keeps each A_t row resident until its last consumer.
        int32_t curJ = -1;
        for (uint32_t e = 0; e < p_; ++e)
        {
            const int32_t code = codeA_.GetValue(e);
            const int32_t j = code & static_cast<int32_t>(MACE_SCG_CODE_J_MASK);
            if (j != curJ)
            {
                ScgSync<HardEvent::V_MTE2>();
                DataCopyPad(atRow, aTGm_[static_cast<uint64_t>(static_cast<uint32_t>(j)) * mc_ + m0],
                            ScgFloatCopyParams(vtCur), padKeep);
                ScgSync<HardEvent::MTE2_V>();
                curJ = j;
            }
            const uint32_t w = static_cast<uint32_t>((code >> MACE_SCG_CODE_W_SHIFT) & 15);
            const uint32_t v = static_cast<uint32_t>((code >> MACE_SCG_CODE_V_SHIFT) & 15);
            const float val = tabValL_.GetValue(e);
            Mul(tmp, atRow, xtm[v * vt_], vtCur);
            PipeBarrier<PIPE_V>();
            Axpy(out2[w * vt_], tmp, val, vtCur);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void StoreOut2Tile(LocalTensor<float> out2, uint32_t m0, uint32_t vtCur)
    {
        ScgSync<HardEvent::V_MTE3>();
        for (uint32_t r = 0; r < MACE_SC_D; ++r)
        {
            DataCopyPad(out2Gm_[static_cast<uint64_t>(r) * mc_ + m0], out2[r * vt_], ScgFloatCopyParams(vtCur));
        }
        ScgSync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void SetGlobalBuffers(GM_ADDR aT, GM_ADDR xtm, GM_ADDR out2, GM_ADDR tabJ, GM_ADDR tabV,
                                            GM_ADDR tabW, GM_ADDR tabVal)
    {
        aTGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aT), static_cast<uint64_t>(MACE_SC_J_PAD) * mc_);
        xtmGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xtm), static_cast<uint64_t>(MACE_SC_D) * mTotal_);
        out2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out2), static_cast<uint64_t>(MACE_SC_D) * mc_);
        tabJGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabJ), p_);
        tabVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabV), p_);
        tabWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tabW), p_);
        tabValGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tabVal), p_);
    }

    __aicore__ inline void LoadIntTable(LocalTensor<int32_t> destination, const GlobalTensor<int32_t>& source,
                                        const DataCopyPadExtParams<int32_t>& padKeep)
    {
        DataCopyPad(destination, source,
                    DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(p_ * sizeof(int32_t)),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)),
                    padKeep);
    }

    __aicore__ inline void LoadTables()
    {
        DataCopyPadExtParams<int32_t> padKeepI{false, 0, 0, 0};
        DataCopyPadExtParams<float> padKeepF{false, 0, 0, 0.0f};
        if (p_ > 0)
        {
            LoadIntTable(tabJL_, tabJGm_, padKeepI);
            LoadIntTable(tabVIL_, tabVGm_, padKeepI);
            LoadIntTable(tabWIL_, tabWGm_, padKeepI);
            DataCopyPad(tabValL_, tabValGm_, ScgFloatCopyParams(p_), padKeepF);
        }
        ScgSync<HardEvent::MTE2_S>();
        ScgSync<HardEvent::MTE2_V>();
    }

    __aicore__ inline void DecodeTables()
    {
        for (uint32_t e = 0; e < p_; ++e)
        {
            const int32_t j = tabJL_.GetValue(e);
            const int32_t v = tabVIL_.GetValue(e);
            const int32_t w = tabWIL_.GetValue(e);
            codeA_.SetValue(e, j | (w << MACE_SCG_CODE_W_SHIFT) | (v << MACE_SCG_CODE_V_SHIFT));
        }
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t rowV = vt_ * sizeof(float);     // 行宽（8 倍数 → 32B 对齐）
        pipe_.InitBuffer(bufXtm_, MACE_SC_D * rowV);   // 16 行 × vt
        pipe_.InitBuffer(bufOut2_, MACE_SC_D * rowV);  // 16 行 × vt
        pipe_.InitBuffer(bufAt_, rowV);                // 1 行（A_t 行流式）
        pipe_.InitBuffer(bufTmp_, rowV);               // 1 行
        // F7：表 + codeA 按 P_MAX=1024 静态上限（与 host 守卫对齐，非 P'=376 口径）
        pipe_.InitBuffer(bufTabJ_, MACE_SCG_P_MAX * sizeof(int32_t));
        pipe_.InitBuffer(bufTabV_, MACE_SCG_P_MAX * sizeof(int32_t));
        pipe_.InitBuffer(bufTabW_, MACE_SCG_P_MAX * sizeof(int32_t));
        pipe_.InitBuffer(bufTabVal_, MACE_SCG_P_MAX * sizeof(float));
        pipe_.InitBuffer(bufCodeA_, MACE_SCG_P_MAX * sizeof(int32_t));
        tabJL_ = bufTabJ_.Get<int32_t>();
        tabVIL_ = bufTabV_.Get<int32_t>();
        tabWIL_ = bufTabW_.Get<int32_t>();
        tabValL_ = bufTabVal_.Get<float>();
        codeA_ = bufCodeA_.Get<int32_t>();
    }

    TPipe pipe_;
    uint32_t blockNum_ = 1;
    uint32_t validNodes_ = 0;
    uint32_t mc_ = 0;      // 本 chunk A_t/out2 行跨度（tiling 驱动）
    uint32_t mTotal_ = 0;  // xtm 全局行跨度
    uint32_t p_ = 0;
    uint32_t vt_ = MACE_SCG_VT_DEFAULT;
    uint32_t nodeBegin_ = 0;
    uint32_t nodeEnd_ = 0;

    GlobalTensor<float> aTGm_, xtmGm_, out2Gm_, tabValGm_;
    GlobalTensor<int32_t> tabJGm_, tabVGm_, tabWGm_;

    TBuf<TPosition::VECCALC> bufXtm_, bufOut2_, bufAt_, bufTmp_;
    TBuf<TPosition::VECCALC> bufTabJ_, bufTabV_, bufTabW_, bufTabVal_, bufCodeA_;
    LocalTensor<int32_t> tabJL_, tabVIL_, tabWIL_, codeA_;
    LocalTensor<float> tabValL_;
};

}  // namespace mace_sc_sparse_cg

// K2' 单 launch（out2 [16, mc] 生成）。chunk 内 K1(gen_a 写 A_t)→K2'(读 A_t 写 out2)
// →K3'(读 out2) 同 stream 串行（Phase-1 chunk 流水契约）；核内无跨核依赖、无 atomic。
