/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Fused MACE conv_tp (e3nn TensorProduct, connection 'uvu', external weights), forward + backward.
//
//   fwd: out[e, c0 + u*dOut + m] = W[e, p, u] * sum_{j<dIn} X[e, a0 + u*dIn + j] * Yt[e, ytOff + m*dIn + j]
//   bwd: grad_W[e,p,u]      = sum_m G[k][m][u] * sum_j X[u,j] * Yt[k][m][j]
//        grad_X[e,u,j]      = sum_{k,m} W[e,p,u] * Yt[k][m][j] * G[k][m][u]
//        grad_Yt[e,k][m][j] = sum_u W[e,p,u] * X[u,j] * G[k][m][u]
//
// Yt[e, k][m][j] = sum_b y[e, b] * C_k[m, j, b] is the per-edge Clebsch-Gordan contraction, computed
// outside the kernels as a (E,16) x (16,K) matmul; grad_y is grad_Yt @ C^T. The plan and index
// tables are built by reference/reference.py and documented in ../mace_conv_tp_fused_tiling.h.
//
// Tiling: a tile is MCT_TILE = 4 edges and the vector lanes of one elementwise op are (edge, u) =
// 512 contiguous floats.  On Ascend 910B a vector instruction costs ~26 cycles of fixed overhead
// plus ~1/16 cycle per element, so 512-element instructions are ~2.5x cheaper per element than
// 128-element ones.  The per-edge coefficients Yt are broadcast to (edge, u) once per output block
// (in chunks of MCT_BCAST_CHUNK values) with two Brcb rounds.  Per block the UB layout of the
// component buffer is (m, edge, u) so that every vector op is contiguous; it is transposed to
// (edge, m, u) with d_out strided copies and stored in the interleaved (edge, u, m) layout with
// one Gather per edge.
#define MCT_DEVICE 1
// kernel_operator.h must come first: it defines __aicore__ for the host-stub compile of this file.
// clang-format off
#include "kernel_operator.h"
#include "../mace_conv_tp_fused_tiling.h"
// clang-format on

constexpr u32 T = MCT_TILE;
constexpr u32 LANES = MCT_LANES;
constexpr u32 CH = MCT_BCAST_CHUNK;

// The UB tensors every tile of both kernels works with.
struct TileLocals
{
    AscendC::LocalTensor<float> xL, ytL, xcol, bsrc, bmid, sbuf, planar, planarT;
    AscendC::LocalTensor<u32> ix;
};

// Everything the forward and the backward kernel share: the geometry from the tiling, this core's
// edge range, the plan and index tables, the tile input queues and the block work buffers. The
// derived kernel only adds its own outputs and the per-block arithmetic.
template <typename Derived>
class KernelMaceConvTpBase
{
   public:
    __aicore__ inline KernelMaceConvTpBase(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Process()
    {
        if (!GeometryMatchesPlan()) return;
        for (u32 e0 = start_; e0 < end_; e0 += T)
        {
            u32 cnt = end_ - e0;
            if (cnt > T) cnt = T;
            CopyIn(e0, cnt);
            static_cast<Derived*>(this)->Compute(e0, cnt);
        }
    }

   protected:
    __aicore__ inline void InitBase(const __gm__ MaceConvTpTiling* t, GM_ADDR x, GM_ADDR yt, GM_ADDR w, GM_ADDR plan,
                                    GM_ADDR idx)
    {
        tiling_ = t;
        numEdges_ = t->numEdges;
        dimIn1_ = t->dimIn1;
        dimOut_ = t->dimOut;
        nPaths_ = t->nPaths;
        ytLen_ = t->ytLen;
        nIdx_ = t->nIdx;
        u32 tiles = (numEdges_ + T - 1) / T;
        u32 per = (tiles + t->blockNum - 1) / t->blockNum;
        start_ = AscendC::GetBlockIdx() * per * T;
        end_ = start_ + per * T;
        if (end_ > numEdges_) end_ = numEdges_;
        if (start_ >= end_) start_ = end_ = 0;

        u64 ne = numEdges_;
        xGm.SetGlobalBuffer((__gm__ float*)x, ne * dimIn1_);
        ytGm.SetGlobalBuffer((__gm__ float*)yt, ne * ytLen_);
        wGm.SetGlobalBuffer((__gm__ float*)w, ne * nPaths_ * MCT_MUL);
        planGm.SetGlobalBuffer((__gm__ u32*)plan, MCT_PLAN_WORDS);
        idxGm.SetGlobalBuffer((__gm__ u32*)idx, nIdx_);

        pipe_->InitBuffer(planBuf_, MCT_PLAN_WORDS * sizeof(u32));
        pipe_->InitBuffer(idxBuf_, ((nIdx_ + 7) / 8) * 8 * sizeof(u32));
        LoadPlan();
    }

    // The queue and buffer sizes both kernels use; the caller adds its own before this.
    __aicore__ inline void InitWorkBuffers()
    {
        pipe_->InitBuffer(xQ_, 1, T * dimIn1_ * sizeof(float));
        pipe_->InitBuffer(ytQ_, 2, T * ((ytLen_ + 7) / 8) * 8 * sizeof(float));
        pipe_->InitBuffer(wQ_, 2, LANES * sizeof(float));
        pipe_->InitBuffer(xcolBuf_, MCT_MAX_IN1 * MCT_MAX_D_IN * LANES * sizeof(float));
        pipe_->InitBuffer(planarBuf_, MCT_MAX_D_OUT * LANES * sizeof(float));
        pipe_->InitBuffer(planarTBuf_, T * 8 * MCT_MUL * sizeof(float));
        pipe_->InitBuffer(bsrcBuf_, (8 * CH + 8) * sizeof(float));
        pipe_->InitBuffer(bmidBuf_, (64 * CH + 64) * sizeof(float));
        pipe_->InitBuffer(sbufBuf_, CH * LANES * sizeof(float));
        pipe_->InitBuffer(colBuf_, LANES * sizeof(float));
    }

    __aicore__ inline void LoadPlan()
    {
        AscendC::LocalTensor<u32> pl = planBuf_.Get<u32>();
        AscendC::DataCopy(pl, planGm, MCT_PLAN_WORDS);
        AscendC::LocalTensor<u32> ix = idxBuf_.Get<u32>();
        AscendC::DataCopy(ix, idxGm, ((nIdx_ + 7) / 8) * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        nBcast_ = pl.GetValue(MCT_PLAN_N_BCAST);
        kPad_ = pl.GetValue(MCT_PLAN_K_PAD);
        nBlocks_ = pl.GetValue(MCT_PLAN_N_BLOCKS);
        nIn1_ = pl.GetValue(MCT_PLAN_N_IN1);
        if (nBlocks_ > MCT_MAX_BLOCKS) nBlocks_ = MCT_MAX_BLOCKS;
        if (nIn1_ > MCT_MAX_IN1) nIn1_ = MCT_MAX_IN1;
        for (u32 j = 0; j < MCT_MAX_IN1; j++)
        {
            inXOff_[j] = pl.GetValue(MCT_PLAN_IN_DESC + 2 * j);
            inDIn_[j] = pl.GetValue(MCT_PLAN_IN_DESC + 2 * j + 1);
        }
        for (u32 k = 0; k < MCT_MAX_BLOCKS; k++)
        {
            u32 o = MCT_PLAN_BLOCK + MCT_PLAN_BLOCK_WORDS * k;
            bDOut_[k] = pl.GetValue(o);
            bOutOff_[k] = pl.GetValue(o + 1);
            bInBlk_[k] = pl.GetValue(o + 2);
            bWOff_[k] = pl.GetValue(o + 3);
            bYtOff_[k] = pl.GetValue(o + 4);
            bBcast_[k] = pl.GetValue(o + 6);
        }
    }

    // The plan buffer is on the device, so the host API can only validate the caller's sizes. Compare
    // them with the plan header here and compute nothing when they disagree.
    __aicore__ inline bool GeometryMatchesPlan()
    {
        AscendC::LocalTensor<u32> pl = planBuf_.Get<u32>();
        AscendC::DataCopy(pl, planGm, MCT_PLAN_WORDS);
        AscendC::PipeBarrier<PIPE_ALL>();
        const __gm__ MaceConvTpTiling* t = tiling_;
        return t != nullptr && t->blockNum > 0 && pl.GetValue(MCT_PLAN_MUL) == MCT_MUL &&
               pl.GetValue(MCT_PLAN_DIM_IN1) == t->dimIn1 && pl.GetValue(MCT_PLAN_DIM_OUT) == t->dimOut &&
               pl.GetValue(MCT_PLAN_N_PATHS) == t->nPaths && pl.GetValue(MCT_PLAN_YT_LEN) == t->ytLen &&
               pl.GetValue(MCT_PLAN_N_IDX) == t->nIdx;
    }

    __aicore__ inline void CopyIn(u32 e0, u32 cnt)
    {
        AscendC::LocalTensor<float> xL = xQ_.AllocTensor<float>();
        AscendC::DataCopy(xL, xGm[(u64)e0 * dimIn1_], cnt * dimIn1_);
        xQ_.EnQue(xL);
        AscendC::LocalTensor<float> ytL = ytQ_.AllocTensor<float>();
        AscendC::DataCopyPad(ytL, ytGm[(u64)e0 * ytLen_], {1, static_cast<u32>(cnt * ytLen_ * sizeof(float)), 0, 0, 0},
                             {false, 0, 0, 0});
        ytQ_.EnQue(ytL);
    }

    __aicore__ inline TileLocals FetchLocals()
    {
        TileLocals l;
        l.xL = xQ_.DeQue<float>();
        l.ytL = ytQ_.DeQue<float>();
        l.xcol = xcolBuf_.Get<float>();
        l.bsrc = bsrcBuf_.Get<float>();
        l.bmid = bmidBuf_.Get<float>();
        l.sbuf = sbufBuf_.Get<float>();
        l.planar = planarBuf_.Get<float>();
        l.planarT = planarTBuf_.Get<float>();
        l.ix = idxBuf_.Get<u32>();
        return l;
    }

    __aicore__ inline void ReleaseInputs(TileLocals& l)
    {
        xQ_.FreeTensor(l.xL);
        ytQ_.FreeTensor(l.ytL);
    }

    // xcol[j][e][u] = X[e][u*dIn + j]
    __aicore__ inline void GatherColumns(const TileLocals& l, u32 cnt)
    {
        TransposeColumns(l, cnt, true, l.xcol, l.xL);
        for (u32 j = 0; j < nIn1_; j++)
        {
            if (inDIn_[j] == 1)
            {
                u32 xo = j * MCT_MAX_D_IN * LANES;
                AscendC::DataCopy(l.xcol[xo], l.xL[inXOff_[j]],
                                  {static_cast<u16>(cnt), static_cast<u16>(MCT_MUL / 8),
                                   static_cast<u16>((dimIn1_ - MCT_MUL) / 8), 0});
            }
        }
    }

    // Input blocks with d_in > 1: (edge, u, j) interleaved <-> (j, edge, u) planar, one edge at a time.
    // toPlanar gathers ``interleaved`` (X) into the planar columns with the X table; otherwise the
    // planar columns (grad_X) go through a per-edge planar scratch and the A table back to
    // ``interleaved``. Blocks with d_in == 1 are a plain strided copy and stay with the caller.
    __aicore__ inline void TransposeColumns(const TileLocals& l, u32 cnt, bool toPlanar,
                                            const AscendC::LocalTensor<float>& planar,
                                            const AscendC::LocalTensor<float>& interleaved)
    {
        AscendC::LocalTensor<float> t = colBuf_.Get<float>();
        for (u32 j = 0; j < nIn1_; j++)
        {
            u32 dIn = inDIn_[j];
            u32 xo = j * MCT_MAX_D_IN * LANES;
            if (dIn == 1) continue;
            for (u32 e = 0; e < cnt; e++)
            {
                for (u32 jj = 0; jj < dIn; jj++)
                {
                    if (toPlanar)
                    {
                        AscendC::Gather(planar[xo + jj * LANES + e * MCT_MUL], interleaved[e * dimIn1_ + inXOff_[j]],
                                        l.ix[MCT_OFF_X + MctIdxXOff(dIn) + jj * MCT_MUL], 0, MCT_MUL);
                    }
                    else
                    {
                        AscendC::DataCopy(t[jj * MCT_MUL], planar[xo + jj * LANES + e * MCT_MUL], MCT_MUL);
                    }
                }
                if (!toPlanar)
                {
                    AscendC::Gather(interleaved[e * dimIn1_ + inXOff_[j]], t, l.ix[MCT_OFF_A + MctIdxOff(dIn)], 0,
                                    dIn * MCT_MUL);
                }
            }
        }
    }

    // sbuf[(c*T + e)*128 + u] = Yt[e][ytOff + c] for the nc coefficients of block k starting at m0
    __aicore__ inline void BroadcastChunk(const TileLocals& l, u32 k, u32 dIn, u32 m0, u32 nc)
    {
        AscendC::Gather(l.bsrc, l.ytL, l.ix[MCT_OFF_BCAST + bBcast_[k] + 8 * m0 * dIn], 0, 8 * nc);
        AscendC::Brcb(l.bmid, l.bsrc, static_cast<u8>(nc), {1, 8});
        AscendC::Brcb(l.sbuf, l.bmid, static_cast<u8>(8 * nc), {1, 8});
    }

    // W[e][u] of path k for the tile
    __aicore__ inline AscendC::LocalTensor<float> LoadWeights(u32 e0, u32 cnt, u32 k)
    {
        AscendC::LocalTensor<float> wL = wQ_.AllocTensor<float>();
        AscendC::DataCopy(
            wL, wGm[(u64)e0 * nPaths_ * MCT_MUL + bWOff_[k]],
            {static_cast<u16>(cnt), static_cast<u16>(MCT_MUL / 8), static_cast<u16>((nPaths_ - 1) * MCT_MUL / 8), 0});
        wQ_.EnQue(wL);
        return wQ_.DeQue<float>();
    }

    AscendC::TPipe* pipe_;
    const __gm__ MaceConvTpTiling* tiling_;
    u32 numEdges_, dimIn1_, dimOut_, nPaths_, ytLen_, nBlocks_, nIn1_, nIdx_, nBcast_, kPad_;
    u32 start_, end_;
    u32 inXOff_[MCT_MAX_IN1], inDIn_[MCT_MAX_IN1];
    u32 bDOut_[MCT_MAX_BLOCKS], bOutOff_[MCT_MAX_BLOCKS], bInBlk_[MCT_MAX_BLOCKS], bWOff_[MCT_MAX_BLOCKS],
        bYtOff_[MCT_MAX_BLOCKS], bBcast_[MCT_MAX_BLOCKS];
    AscendC::GlobalTensor<float> xGm, ytGm, wGm;
    AscendC::GlobalTensor<u32> planGm, idxGm;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> xQ_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> ytQ_, wQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> planBuf_, idxBuf_, xcolBuf_, planarBuf_, planarTBuf_, bsrcBuf_, bmidBuf_,
        sbufBuf_, colBuf_;
};

class KernelMaceConvTpFwd : public KernelMaceConvTpBase<KernelMaceConvTpFwd>
{
   public:
    __aicore__ inline KernelMaceConvTpFwd(AscendC::TPipe* pipe) : KernelMaceConvTpBase(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR yt, GM_ADDR w, GM_ADDR out, GM_ADDR plan, GM_ADDR idx,
                                const __gm__ MaceConvTpTiling* t)
    {
        InitBase(t, x, yt, w, plan, idx);
        outGm.SetGlobalBuffer((__gm__ float*)out, static_cast<u64>(numEdges_) * dimOut_);
        pipe_->InitBuffer(outQ_, 2, T * MCT_MAX_D_OUT * MCT_MUL * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, LANES * sizeof(float));
        InitWorkBuffers();
    }

    __aicore__ inline void Compute(u32 e0, u32 cnt)
    {
        TileLocals l = FetchLocals();
        GatherColumns(l, cnt);
        for (u32 k = 0; k < nBlocks_; k++)
        {
            ForwardBlock(l, e0, cnt, k);
        }
        ReleaseInputs(l);
    }

   private:
    __aicore__ inline void ForwardBlock(const TileLocals& l, u32 e0, u32 cnt, u32 k)
    {
        AscendC::LocalTensor<float> wL = LoadWeights(e0, cnt, k);
        PlanarProducts(l, k, wL);
        StoreBlock(l, e0, cnt, k);
        wQ_.FreeTensor(wL);
    }

    // planar[m][e][u] = W[e][u] * sum_j X[e][u][j] * Yt[e][ytOff + m*dIn + j]
    __aicore__ inline void PlanarProducts(const TileLocals& l, u32 k, const AscendC::LocalTensor<float>& wL)
    {
        u32 dOut = bDOut_[k];
        u32 dIn = inDIn_[bInBlk_[k]];
        u32 xo = bInBlk_[k] * MCT_MAX_D_IN * LANES;
        AscendC::LocalTensor<float> tmp = tmpBuf_.Get<float>();
        u32 mcMax = (dIn == 1) ? CH : CH / dIn;
        for (u32 m0 = 0; m0 < dOut; m0 += mcMax)
        {
            u32 mc = dOut - m0 < mcMax ? dOut - m0 : mcMax;
            BroadcastChunk(l, k, dIn, m0, mc * dIn);
            for (u32 mi = 0; mi < mc; mi++)
            {
                u32 m = m0 + mi;
                u32 c = mi * dIn;
                AscendC::Mul(l.planar[m * LANES], l.xcol[xo], l.sbuf[c * LANES], LANES);
                for (u32 j = 1; j < dIn; j++)
                {
                    AscendC::Mul(tmp, l.xcol[xo + j * LANES], l.sbuf[(c + j) * LANES], LANES);
                    AscendC::Add(l.planar[m * LANES], l.planar[m * LANES], tmp, LANES);
                }
                AscendC::Mul(l.planar[m * LANES], l.planar[m * LANES], wL, LANES);
            }
        }
    }

    // (m, edge, u) -> (edge, m, u) -> interleaved (edge, u, m) -> GM
    __aicore__ inline void StoreBlock(const TileLocals& l, u32 e0, u32 cnt, u32 k)
    {
        u32 dOut = bDOut_[k];
        u32 dOutPad = MctPad(dOut);
        for (u32 m = 0; m < dOut; m++)
        {
            AscendC::DataCopy(
                l.planarT[m * MCT_MUL], l.planar[m * LANES],
                {static_cast<u16>(T), static_cast<u16>(MCT_MUL / 8), 0, static_cast<u16>((dOutPad - 1) * MCT_MUL / 8)});
        }
        AscendC::LocalTensor<float> outL = outQ_.AllocTensor<float>();
        for (u32 e = 0; e < cnt; e++)
        {
            if (dOut == 1)
            {
                AscendC::DataCopy(outL[e * MCT_MUL], l.planarT[e * dOutPad * MCT_MUL], MCT_MUL);
            }
            else
            {
                AscendC::Gather(outL[e * dOut * MCT_MUL], l.planarT[e * dOutPad * MCT_MUL],
                                l.ix[MCT_OFF_A + MctIdxOff(dOut)], 0, dOut * MCT_MUL);
            }
        }
        outQ_.EnQue(outL);
        AscendC::LocalTensor<float> o = outQ_.DeQue<float>();
        AscendC::DataCopyPad(outGm[(u64)e0 * dimOut_ + bOutOff_[k]], o,
                             {static_cast<u16>(cnt), static_cast<u32>(dOut * MCT_MUL * sizeof(float)), 0,
                              static_cast<u32>((dimOut_ - dOut * MCT_MUL) * sizeof(float)), 0});
        outQ_.FreeTensor(o);
    }

    AscendC::GlobalTensor<float> outGm;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;
};

extern "C" __global__ __aicore__ void mace_conv_tp_fused_forward_kernel(GM_ADDR x, GM_ADDR yt, GM_ADDR w, GM_ADDR out,
                                                                        GM_ADDR plan, GM_ADDR idx, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    KernelMaceConvTpFwd op(&pipe);
    op.Init(x, yt, w, out, plan, idx, (__gm__ MaceConvTpTiling*)tiling);
    op.Process();
}

// ---------------------------------------------------------------------------
// The per-block state of the backward kernel.
struct BwdScratch
{
    AscendC::LocalTensor<float> wL, a, gw, gytT;
    u32 gytOff = 0;
};

class KernelMaceConvTpBwd : public KernelMaceConvTpBase<KernelMaceConvTpBwd>
{
   public:
    __aicore__ inline KernelMaceConvTpBwd(AscendC::TPipe* pipe) : KernelMaceConvTpBase(pipe) {}

    __aicore__ inline void Init(GM_ADDR gout, GM_ADDR x, GM_ADDR yt, GM_ADDR w, GM_ADDR gx, GM_ADDR gw, GM_ADDR gyt,
                                GM_ADDR plan, GM_ADDR idx, const __gm__ MaceConvTpTiling* t)
    {
        InitBase(t, x, yt, w, plan, idx);
        u64 ne = numEdges_;
        goutGm.SetGlobalBuffer((__gm__ float*)gout, ne * dimOut_);
        gxGm.SetGlobalBuffer((__gm__ float*)gx, ne * dimIn1_);
        gwGm.SetGlobalBuffer((__gm__ float*)gw, ne * nPaths_ * MCT_MUL);
        gytGm.SetGlobalBuffer((__gm__ float*)gyt, ne * ytLen_);

        // grad_Yt tile: block-major (block, c, 8) partial sums followed by the (edge, kPad) rows
        gytBlockLen_ = 0;
        for (u32 k = 0; k < nBlocks_; k++)
        {
            gytBlockLen_ += 8 * bDOut_[k] * inDIn_[bInBlk_[k]];
        }
        pipe_->InitBuffer(goutQ_, 1, T * MCT_MAX_D_OUT * MCT_MUL * sizeof(float));
        pipe_->InitBuffer(gxQ_, 1, T * dimIn1_ * sizeof(float));
        pipe_->InitBuffer(gytQ_, 1, (gytBlockLen_ + kPad_) * T * sizeof(float));
        pipe_->InitBuffer(aBuf_, MCT_MAX_D_IN * LANES * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, 3 * LANES * sizeof(float));
        pipe_->InitBuffer(gxPlanarBuf_, MCT_MAX_IN1 * MCT_MAX_D_IN * LANES * sizeof(float));
        pipe_->InitBuffer(gwQ_, 2, LANES * sizeof(float));
        InitWorkBuffers();
    }

    __aicore__ inline void Compute(u32 e0, u32 cnt)
    {
        TileLocals l = FetchLocals();
        GatherColumns(l, cnt);
        ClearGradX();
        BwdScratch s;
        s.gytT = gytQ_.AllocTensor<float>();
        for (u32 k = 0; k < nBlocks_; k++)
        {
            BackwardBlock(l, e0, cnt, k, s);
        }
        StoreGradX(l, cnt);
        ReleaseInputs(l);
        StoreGradYt(l, e0, cnt, s.gytT);
    }

   private:
    __aicore__ inline void ClearGradX()
    {
        AscendC::LocalTensor<float> gxp = gxPlanarBuf_.Get<float>();
        for (u32 j = 0; j < nIn1_; j++)
        {
            u32 xo = j * MCT_MAX_D_IN * LANES;
            AscendC::Duplicate(gxp[xo], 0.0f, static_cast<int32_t>(inDIn_[j] * LANES));
        }
    }

    // grad_out block: interleaved (edge, u, m) -> (edge, m, u) -> (m, edge, u)
    __aicore__ inline void LoadGradOut(const TileLocals& l, u32 e0, u32 cnt, u32 k)
    {
        u32 dOut = bDOut_[k];
        u32 dOutPad = MctPad(dOut);
        AscendC::LocalTensor<float> gL = goutQ_.AllocTensor<float>();
        AscendC::DataCopy(gL, goutGm[(u64)e0 * dimOut_ + bOutOff_[k]],
                          {static_cast<u16>(cnt), static_cast<u16>(dOut * MCT_MUL / 8),
                           static_cast<u16>((dimOut_ - dOut * MCT_MUL) / 8), 0});
        goutQ_.EnQue(gL);
        gL = goutQ_.DeQue<float>();
        for (u32 e = 0; e < cnt; e++)
        {
            if (dOut == 1)
            {
                AscendC::DataCopy(l.planarT[e * dOutPad * MCT_MUL], gL[e * MCT_MUL], MCT_MUL);
            }
            else
            {
                AscendC::Gather(l.planarT[e * dOutPad * MCT_MUL], gL[e * dOut * MCT_MUL],
                                l.ix[MCT_OFF_B + MctIdxOff(dOut)], 0, dOut * MCT_MUL);
            }
        }
        for (u32 m = 0; m < dOut; m++)
        {
            AscendC::DataCopy(
                l.planar[m * LANES], l.planarT[m * MCT_MUL],
                {static_cast<u16>(T), static_cast<u16>(MCT_MUL / 8), static_cast<u16>((dOutPad - 1) * MCT_MUL / 8), 0});
        }
        goutQ_.FreeTensor(gL);
    }

    // grad_W, grad_X and the grad_Yt partial sums of the mc output components starting at m0
    __aicore__ inline void Accumulate(const TileLocals& l, u32 k, u32 dIn, u32 m0, u32 mc, const BwdScratch& s)
    {
        u32 xo = bInBlk_[k] * MCT_MAX_D_IN * LANES;
        AscendC::LocalTensor<float> t = tmpBuf_.Get<float>();
        AscendC::LocalTensor<float> tb = t[LANES];
        AscendC::LocalTensor<float> wg = t[2 * LANES];
        AscendC::LocalTensor<float> gxp = gxPlanarBuf_.Get<float>();
        for (u32 mi = 0; mi < mc; mi++)
        {
            u32 m = m0 + mi;
            u32 c = mi * dIn;
            AscendC::LocalTensor<float> g = l.planar[m * LANES];
            // t = sum_j Yt[k][m][j] * X[:, j]
            AscendC::Mul(t, l.xcol[xo], l.sbuf[c * LANES], LANES);
            for (u32 j = 1; j < dIn; j++)
            {
                AscendC::Mul(tb, l.xcol[xo + j * LANES], l.sbuf[(c + j) * LANES], LANES);
                AscendC::Add(t, t, tb, LANES);
            }
            // grad_W[p] += g * t ; wg = W[p] * g
            AscendC::Mul(tb, g, t, LANES);
            AscendC::Add(s.gw, s.gw, tb, LANES);
            AscendC::Mul(wg, s.wL, g, LANES);
            for (u32 j = 0; j < dIn; j++)
            {
                // grad_X[:, j] += Yt[k][m][j] * W[p] * g
                AscendC::Mul(tb, wg, l.sbuf[(c + j) * LANES], LANES);
                AscendC::Add(gxp[xo + j * LANES], gxp[xo + j * LANES], tb, LANES);
                // grad_Yt[k][m][j] = dot(A[j], g): one instruction instead of T ReduceSum gives 8 partial
                // sums of 64 channels, written straight into the block's (c, 8) region of the grad_Yt
                // tile; slots 2e and 2e+1 belong to edge e and are added after the final gather
                AscendC::Mul(tb, s.a[j * LANES], g, LANES);
                AscendC::WholeReduceSum(s.gytT[s.gytOff + (m * dIn + j) * 8], tb, 64, 8, 1, 1, 8);
            }
        }
    }

    __aicore__ inline void BackwardBlock(const TileLocals& l, u32 e0, u32 cnt, u32 k, BwdScratch& s)
    {
        u32 dOut = bDOut_[k];
        u32 dIn = inDIn_[bInBlk_[k]];
        u32 xo = bInBlk_[k] * MCT_MAX_D_IN * LANES;
        LoadGradOut(l, e0, cnt, k);
        s.wL = LoadWeights(e0, cnt, k);
        s.a = aBuf_.Get<float>();
        for (u32 j = 0; j < dIn; j++)
        {
            AscendC::Mul(s.a[j * LANES], s.wL, l.xcol[xo + j * LANES], LANES);
        }
        // grad_W of this path goes through a queue: the store of the previous block (MTE3) and
        // the zero-init of this one (V) would otherwise race on the same TBuf
        s.gw = gwQ_.AllocTensor<float>();
        AscendC::Duplicate(s.gw, 0.0f, static_cast<int32_t>(LANES));
        u32 mcMax = (dIn == 1) ? CH : CH / dIn;
        for (u32 m0 = 0; m0 < dOut; m0 += mcMax)
        {
            u32 mc = dOut - m0 < mcMax ? dOut - m0 : mcMax;
            BroadcastChunk(l, k, dIn, m0, mc * dIn);
            Accumulate(l, k, dIn, m0, mc, s);
        }
        wQ_.FreeTensor(s.wL);
        gwQ_.EnQue(s.gw);
        AscendC::LocalTensor<float> gwo = gwQ_.DeQue<float>();
        AscendC::DataCopy(
            gwGm[(u64)e0 * nPaths_ * MCT_MUL + bWOff_[k]], gwo,
            {static_cast<u16>(cnt), static_cast<u16>(MCT_MUL / 8), 0, static_cast<u16>((nPaths_ - 1) * MCT_MUL / 8)});
        gwQ_.FreeTensor(gwo);
        s.gytOff += 8 * dOut * dIn;
    }

    // grad_X: planar (j, edge, u) -> interleaved (edge, u, j); the queue tensor is written by StoreGradYt
    __aicore__ inline void StoreGradX(const TileLocals& l, u32 cnt)
    {
        AscendC::LocalTensor<float> gxL = gxQ_.AllocTensor<float>();
        AscendC::LocalTensor<float> gxp = gxPlanarBuf_.Get<float>();
        TransposeColumns(l, cnt, false, gxp, gxL);
        for (u32 j = 0; j < nIn1_; j++)
        {
            if (inDIn_[j] == 1)
            {
                u32 xo = j * MCT_MAX_D_IN * LANES;
                AscendC::DataCopy(gxL[inXOff_[j]], gxp[xo],
                                  {static_cast<u16>(cnt), static_cast<u16>(MCT_MUL / 8), 0,
                                   static_cast<u16>((dimIn1_ - MCT_MUL) / 8)});
            }
        }
        gxQ_.EnQue(gxL);
    }

    // gather the two 64-channel partial sums per edge into rows, then write grad_X and grad_Yt
    __aicore__ inline void StoreGradYt(const TileLocals& l, u32 e0, u32 cnt, AscendC::LocalTensor<float>& gytT)
    {
        AscendC::LocalTensor<float> gytRow = gytT[gytBlockLen_ * T];
        AscendC::Gather(gytRow, gytT, l.ix[MCT_OFF_BCAST + nBcast_], 0, T * kPad_);
        // second table: the other 64-channel partial of the same edge; the scratch row goes into the
        // grad_out transposition buffer, which is free once the block loop is over
        AscendC::LocalTensor<float> gytTmp = l.planarT;
        AscendC::Gather(gytTmp, gytT, l.ix[MCT_OFF_BCAST + nBcast_ + T * kPad_], 0, T * kPad_);
        AscendC::Add(gytRow, gytRow, gytTmp, T * kPad_);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LocalTensor<float> g = gxQ_.DeQue<float>();
        AscendC::DataCopy(gxGm[(u64)e0 * dimIn1_], g, cnt * dimIn1_);
        gxQ_.FreeTensor(g);
        AscendC::DataCopyPad(gytGm[(u64)e0 * ytLen_], gytRow,
                             {static_cast<u16>(cnt), static_cast<u32>(ytLen_ * sizeof(float)),
                              static_cast<u32>((kPad_ - ytLen_) / 8), 0, 0});
        gytQ_.FreeTensor(gytT);
    }

    u32 gytBlockLen_;
    AscendC::GlobalTensor<float> goutGm, gxGm, gwGm, gytGm;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> goutQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> gxQ_, gytQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> gwQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> aBuf_, tmpBuf_, gxPlanarBuf_;
};

extern "C" __global__ __aicore__ void mace_conv_tp_fused_backward_kernel(GM_ADDR gout, GM_ADDR x, GM_ADDR yt, GM_ADDR w,
                                                                         GM_ADDR gx, GM_ADDR gw, GM_ADDR gyt,
                                                                         GM_ADDR plan, GM_ADDR idx, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    KernelMaceConvTpBwd op(&pipe);
    op.Init(gout, x, yt, w, gx, gw, gyt, plan, idx, (__gm__ MaceConvTpTiling*)tiling);
    op.Process();
}
