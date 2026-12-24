/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Fused symmetric contraction (MACE product basis, correlation 3), forward + backward.
//
//   out[r, c, w] = sum_x A1[e,w,x,c] x[r,c,x]
//                + sum_{x<=y} A2s[e,w,(x,y),c]      x[r,c,x] x[r,c,y]
//                + sum_{x<=y<=i} A3s[e,w,(x,y,i),c] x[r,c,x] x[r,c,y] x[r,c,i]
//
// A (nElem, dOut, 968, 8, 128) holds the three coefficient tensors in monomial order (singles, pairs,
// triples); the row -> element map is given by eoff (nElem + 1 offsets into rows sorted by element).
// The vector lanes of one elementwise op are (8 rows, 128 channels) = 1024 floats; the coefficient
// tensor is stored pre-expanded over the 8 rows, so every (w, monomial) is one contiguous load.
#define MST_DEVICE 1
// kernel_operator.h must come first: it defines __aicore__ for the host-stub compile of this file.
// clang-format off
#include "kernel_operator.h"
#include "../mace_symcon_fused_tiling.h"
// clang-format on

constexpr u32 T = MST_TILE;
constexpr u32 LANES = MST_LANES;

// Walks the 968 monomials of a degree-3 product basis in the order the coefficient tensor stores
// them: the 16 singles x_a, then the 136 pairs x_a x_b with a <= b, then the 816 triples
// x_a x_b x_c with a <= b <= c. The monomial index t is the position in that order. Op keeps the
// tile's tensors and does the per-monomial work.
template <typename Op>
__aicore__ inline void ForEachMonomial(Op& op)
{
    u32 t = 0;
    for (u32 a = 0; a < MST_ELL; a++)
    {
        op.Single(a, t++);
    }
    for (u32 a = 0; a < MST_ELL; a++)
    {
        for (u32 b = a; b < MST_ELL; b++)
        {
            op.Pair(a, b, t++);
        }
    }
    for (u32 a = 0; a < MST_ELL; a++)
    {
        for (u32 b = a; b < MST_ELL; b++)
        {
            for (u32 c = b; c < MST_ELL; c++)
            {
                op.Triple(a, b, c, t++);
            }
        }
    }
}

// What the forward and the backward kernel share: the geometry from the tiling, this core's row
// range, the row -> element offsets, the coefficient tensor and the per-element tile loop.
template <typename Derived>
class KernelMaceSymconBase
{
   public:
    __aicore__ inline KernelMaceSymconBase(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Process()
    {
        for (u32 e = 0; e < nElem_; e++)
        {
            u32 first = static_cast<u32>(eoff_[e]);
            u32 last = static_cast<u32>(eoff_[e + 1]);
            if (first < start_) first = start_;
            if (last > end_) last = end_;
            for (u32 r0 = first; r0 < last; r0 += T)
            {
                u32 cnt = last - r0;
                if (cnt > T) cnt = T;
                LoadTile(r0, cnt);
                static_cast<Derived*>(this)->Compute(r0, cnt, e);
            }
        }
    }

   protected:
    __aicore__ inline void InitBase(const __gm__ MaceSymconTiling* t, GM_ADDR xt, GM_ADDR eoff, GM_ADDR a)
    {
        numRows_ = t->numRows;
        nElem_ = t->nElem;
        dOut_ = t->dOut;
        if (nElem_ > MST_MAX_ELEM) nElem_ = MST_MAX_ELEM;
        u32 tiles = (numRows_ + T - 1) / T;
        // the host API never writes blockNum = 0, but the tiling comes from device memory: a zero
        // from anywhere else must not reach the division
        u32 blocks = t->blockNum == 0 ? 1U : t->blockNum;
        u32 per = (tiles + blocks - 1) / blocks;
        start_ = AscendC::GetBlockIdx() * per * T;
        end_ = start_ + per * T;
        if (end_ > numRows_) end_ = numRows_;
        if (start_ >= end_) start_ = end_ = 0;

        xtGm.SetGlobalBuffer((__gm__ float*)xt, static_cast<u64>(MST_ELL) * numRows_ * MST_C);
        aGm.SetGlobalBuffer((__gm__ float*)a, static_cast<u64>(nElem_) * dOut_ * MST_MT * MST_LANES);
        eoffGm.SetGlobalBuffer((__gm__ i32*)eoff, nElem_ + 1);
        pipe_->InitBuffer(xQ_, 1, MST_ELL * LANES * sizeof(float));
        for (u32 i = 0; i <= nElem_; i++)
        {
            eoff_[i] = eoffGm.GetValue(i);
        }
    }

    // The 16 components of the tile's rows, component-major: xL[i * LANES + row * C + channel]
    __aicore__ inline void LoadTile(u32 r0, u32 cnt)
    {
        AscendC::LocalTensor<float> xL = xQ_.AllocTensor<float>();
        for (u32 i = 0; i < MST_ELL; i++)
        {
            AscendC::DataCopy(xL[i * LANES],
                              xtGm[static_cast<u64>(i) * numRows_ * MST_C + static_cast<u64>(r0) * MST_C], cnt * MST_C);
        }
        xQ_.EnQue(xL);
    }

    AscendC::TPipe* pipe_;
    u32 numRows_, nElem_, dOut_, start_, end_;
    i32 eoff_[MST_MAX_ELEM + 1];
    AscendC::GlobalTensor<float> xtGm, aGm;
    AscendC::GlobalTensor<i32> eoffGm;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> xQ_;
};

class KernelMaceSymconFwd : public KernelMaceSymconBase<KernelMaceSymconFwd>
{
   public:
    __aicore__ inline KernelMaceSymconFwd(AscendC::TPipe* pipe) : KernelMaceSymconBase(pipe) {}

    __aicore__ inline void Init(GM_ADDR xt, GM_ADDR eoff, GM_ADDR a, GM_ADDR out, const __gm__ MaceSymconTiling* t)
    {
        InitBase(t, xt, eoff, a);
        outGm.SetGlobalBuffer((__gm__ float*)out, static_cast<u64>(numRows_) * dOut_ * MST_C);
        pipe_->InitBuffer(outQ_, 2, LANES * sizeof(float));
        pipe_->InitBuffer(taBuf_, LANES * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, 3 * LANES * sizeof(float));
    }

    // acc += A[e, w, t, :, :] * m
    __aicore__ inline void Accum(u32 e, u32 w, u32 t, const AscendC::LocalTensor<float>& m,
                                 const AscendC::LocalTensor<float>& acc, const AscendC::LocalTensor<float>& tb)
    {
        // A[e, w, t, :, :] holds the 128-channel vector already repeated for the T rows of the tile.
        // The tile lives in a TBuf, so the MTE2 -> V and V -> MTE2 order is enforced with explicit events.
        AscendC::LocalTensor<float> ta = taBuf_.Get<float>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::DataCopy(ta,
                          aGm[(static_cast<u64>(e) * dOut_ + w) * MST_MT * MST_LANES + static_cast<u64>(t) * MST_LANES],
                          MST_LANES);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Mul(tb, ta, m, LANES);
        AscendC::Add(acc, acc, tb, LANES);
    }

    __aicore__ inline void Compute(u32 r0, u32 cnt, u32 e)
    {
        AscendC::LocalTensor<float> xL = xQ_.DeQue<float>();
        AscendC::LocalTensor<float> tmp = tmpBuf_.Get<float>();
        Component op;
        op.xL = xL;
        op.tb = tmp;
        op.tm = tmp[LANES];
        op.tm2 = tmp[2 * LANES];
        op.e = e;
        op.lastA = MST_ELL;
        op.lastB = MST_ELL;
        op.kernel = this;
        // one output component at a time: a single accumulator, the monomials are rebuilt per component
        for (u32 w = 0; w < dOut_; w++)
        {
            op.w = w;
            op.acc = outQ_.AllocTensor<float>();
            AscendC::Duplicate(op.acc, 0.0f, static_cast<i32>(LANES));
            ForEachMonomial(op);
            Store(op.acc, r0, cnt, w);
        }
        xQ_.FreeTensor(xL);
    }

   private:
    // The accumulator and the monomial products of one output component of a tile.
    struct Component
    {
        AscendC::LocalTensor<float> xL, acc, tb, tm, tm2;
        u32 e, w, lastA, lastB;
        KernelMaceSymconFwd* kernel;

        __aicore__ inline void Single(u32 a, u32 t) { kernel->Accum(e, w, t, xL[a * LANES], acc, tb); }

        __aicore__ inline void Pair(u32 a, u32 b, u32 t)
        {
            AscendC::Mul(tm, xL[a * LANES], xL[b * LANES], LANES);
            lastA = a;
            lastB = b;
            kernel->Accum(e, w, t, tm, acc, tb);
        }

        __aicore__ inline void Triple(u32 a, u32 b, u32 c, u32 t)
        {
            // x_a x_b is shared by all triples of the same pair
            if (a != lastA || b != lastB)
            {
                AscendC::Mul(tm, xL[a * LANES], xL[b * LANES], LANES);
                lastA = a;
                lastB = b;
            }
            AscendC::Mul(tm2, tm, xL[c * LANES], LANES);
            kernel->Accum(e, w, t, tm2, acc, tb);
        }
    };

    __aicore__ inline void Store(const AscendC::LocalTensor<float>& acc, u32 r0, u32 cnt, u32 w)
    {
        outQ_.EnQue(acc);
        AscendC::LocalTensor<float> o = outQ_.DeQue<float>();
        for (u32 r = 0; r < cnt; r++)  // out is (rows, dOut, 128): consecutive rows are dOut*128 apart
        {
            AscendC::DataCopy(outGm[(static_cast<u64>(r0 + r) * dOut_ + w) * MST_C], o[r * MST_C], MST_C);
        }
        outQ_.FreeTensor(o);
    }

    AscendC::GlobalTensor<float> outGm;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> taBuf_, tmpBuf_;
};

#ifndef MACE_OPP
extern "C" __global__ __aicore__ void mace_symcon_fused_forward_kernel(GM_ADDR xt, GM_ADDR eoff, GM_ADDR a, GM_ADDR out,
                                                                       GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    KernelMaceSymconFwd op(&pipe);
    op.Init(xt, eoff, a, out, (__gm__ MaceSymconTiling*)tiling);
    op.Process();
}
#endif

// ---------------------------------------------------------------------------
// grad_x[r,c,i] = sum_w g[r,c,w] * d out[w] / d x[i];  for every monomial B = sum_w g[w] * A[w,t]
// is scattered to the components of the monomial with the product of the other factors.
class KernelMaceSymconBwd : public KernelMaceSymconBase<KernelMaceSymconBwd>
{
   public:
    __aicore__ inline KernelMaceSymconBwd(AscendC::TPipe* pipe) : KernelMaceSymconBase(pipe) {}

    __aicore__ inline void Init(GM_ADDR xt, GM_ADDR g, GM_ADDR eoff, GM_ADDR a, GM_ADDR gxt,
                                const __gm__ MaceSymconTiling* t)
    {
        InitBase(t, xt, eoff, a);
        gGm.SetGlobalBuffer((__gm__ float*)g, static_cast<u64>(numRows_) * dOut_ * MST_C);
        gxtGm.SetGlobalBuffer((__gm__ float*)gxt, static_cast<u64>(MST_ELL) * numRows_ * MST_C);
        pipe_->InitBuffer(gQ_, 1, dOut_ * LANES * sizeof(float));
        pipe_->InitBuffer(gxQ_, 1, MST_ELL * LANES * sizeof(float));
        pipe_->InitBuffer(coefQ_, 2, LANES * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, 4 * LANES * sizeof(float));
    }

    // B = sum_w g[w] * A[e, w, t, :]
    __aicore__ inline void Coeff(u32 e, u32 t, const AscendC::LocalTensor<float>& g,
                                 const AscendC::LocalTensor<float>& b, const AscendC::LocalTensor<float>& tb)
    {
        for (u32 w = 0; w < dOut_; w++)
        {
            AscendC::LocalTensor<float> ta = coefQ_.AllocTensor<float>();
            AscendC::DataCopy(
                ta, aGm[(static_cast<u64>(e) * dOut_ + w) * MST_MT * MST_LANES + static_cast<u64>(t) * MST_LANES],
                MST_LANES);
            coefQ_.EnQue(ta);
            ta = coefQ_.DeQue<float>();
            AscendC::Mul(tb, ta, g[w * LANES], LANES);
            if (w == 0)
            {
                AscendC::DataCopy(b, tb, LANES);
            }
            else
            {
                AscendC::Add(b, b, tb, LANES);
            }
            coefQ_.FreeTensor(ta);
        }
    }

    // gx[dst] += B * m
    __aicore__ inline void Scatter(const AscendC::LocalTensor<float>& gx, u32 dst, const AscendC::LocalTensor<float>& b,
                                   const AscendC::LocalTensor<float>& m, const AscendC::LocalTensor<float>& tb)
    {
        AscendC::Mul(tb, b, m, LANES);
        AscendC::Add(gx[dst * LANES], gx[dst * LANES], tb, LANES);
    }

    __aicore__ inline void Compute(u32 r0, u32 cnt, u32 e)
    {
        AscendC::LocalTensor<float> xL = xQ_.DeQue<float>();
        AscendC::LocalTensor<float> g = LoadGrad(r0, cnt);
        AscendC::LocalTensor<float> gx = gxQ_.AllocTensor<float>();
        for (u32 i = 0; i < MST_ELL; i++)
        {
            AscendC::Duplicate(gx[i * LANES], 0.0f, static_cast<i32>(LANES));
        }
        AscendC::LocalTensor<float> tmp = tmpBuf_.Get<float>();
        Gradient op;
        op.xL = xL;
        op.g = g;
        op.gx = gx;
        op.tb = tmp;
        op.tm = tmp[LANES];
        op.b = tmp[2 * LANES];
        op.tc = tmp[3 * LANES];
        op.e = e;
        op.lastA = MST_ELL;
        op.lastB = MST_ELL;
        op.kernel = this;
        ForEachMonomial(op);
        Store(gx, r0, cnt);
        xQ_.FreeTensor(xL);
        gQ_.FreeTensor(g);
    }

   private:
    // The upstream gradient, the running grad_x and the scratch of one tile.
    struct Gradient
    {
        AscendC::LocalTensor<float> xL, g, gx, tb, tm, b, tc;
        u32 e, lastA, lastB;
        KernelMaceSymconBwd* kernel;

        __aicore__ inline void Single(u32 a, u32 t)
        {
            kernel->Coeff(e, t, g, b, tb);
            AscendC::Add(gx[a * LANES], gx[a * LANES], b, LANES);
        }

        __aicore__ inline void Pair(u32 a, u32 bb, u32 t)
        {
            kernel->Coeff(e, t, g, b, tb);
            kernel->Scatter(gx, a, b, xL[bb * LANES], tb);
            kernel->Scatter(gx, bb, b, xL[a * LANES], tb);
        }

        __aicore__ inline void Triple(u32 a, u32 bb, u32 c, u32 t)
        {
            // x_a x_b is shared by all triples of the same pair
            if (a != lastA || bb != lastB)
            {
                AscendC::Mul(tm, xL[a * LANES], xL[bb * LANES], LANES);
                lastA = a;
                lastB = bb;
            }
            kernel->Coeff(e, t, g, b, tb);
            AscendC::Mul(tc, xL[bb * LANES], xL[c * LANES], LANES);  // x_b x_c
            kernel->Scatter(gx, a, b, tc, tb);                       // d/dx_a
            AscendC::Mul(tc, xL[a * LANES], xL[c * LANES], LANES);   // x_a x_c
            kernel->Scatter(gx, bb, b, tc, tb);                      // d/dx_b
            kernel->Scatter(gx, c, b, tm, tb);                       // d/dx_c = B * x_a x_b
        }
    };

    // grad_out is (rows, dOut, 128) -> (w, row, channel) in UB
    __aicore__ inline AscendC::LocalTensor<float> LoadGrad(u32 r0, u32 cnt)
    {
        AscendC::LocalTensor<float> g = gQ_.AllocTensor<float>();
        for (u32 w = 0; w < dOut_; w++)
        {
            for (u32 r = 0; r < cnt; r++)
            {
                AscendC::DataCopy(g[w * LANES + r * MST_C], gGm[(static_cast<u64>(r0 + r) * dOut_ + w) * MST_C], MST_C);
            }
        }
        gQ_.EnQue(g);
        return gQ_.DeQue<float>();
    }

    __aicore__ inline void Store(const AscendC::LocalTensor<float>& gx, u32 r0, u32 cnt)
    {
        gxQ_.EnQue(gx);
        AscendC::LocalTensor<float> o = gxQ_.DeQue<float>();
        for (u32 i = 0; i < MST_ELL; i++)
        {
            AscendC::DataCopy(gxtGm[static_cast<u64>(i) * numRows_ * MST_C + static_cast<u64>(r0) * MST_C],
                              o[i * LANES], cnt * MST_C);
        }
        gxQ_.FreeTensor(o);
    }

    AscendC::GlobalTensor<float> gGm, gxtGm;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> gQ_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> coefQ_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> gxQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;
};

#ifndef MACE_OPP
extern "C" __global__ __aicore__ void mace_symcon_fused_backward_kernel(GM_ADDR xt, GM_ADDR g, GM_ADDR eoff, GM_ADDR a,
                                                                        GM_ADDR gxt, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    KernelMaceSymconBwd op(&pipe);
    op.Init(xt, g, eoff, a, gxt, (__gm__ MaceSymconTiling*)tiling);
    op.Process();
}
#endif
