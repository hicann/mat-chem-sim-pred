/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 16-Wide Batch-SIMD Hierarchical Time-Series MinT / WLS Optimal Reconciliation &
 * Non-Negative FISTA Projection Kernel.
 *
 * For each forecast instance in [B, N], builds weighted normal equations H = S^T W S and
 * g = S^T W y_hat, solves unconstrained Cholesky warm-start in UB, runs K accelerated FISTA
 * non-negative projection steps b >= 0, and outputs coherent hierarchy y_rec = S b and WLS loss.
 */

#include "kernel_operator.h"
#include "../op_host/hierarchical_forecast_mint_reconcile_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kTile = 16U;
constexpr uint32_t kMaxN = 24U;
constexpr uint32_t kMaxM = 16U;
constexpr uint32_t kMaxNM = kMaxN * kMaxM;
constexpr uint32_t kMaxMM = kMaxM * kMaxM;

class HierarchicalForecastMintReconcileKernel {
public:
    __aicore__ inline HierarchicalForecastMintReconcileKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR yHat, GM_ADDR wInv, GM_ADDR sumMat,
        GM_ADDR yRecOut, GM_ADDR bBottomOut, GM_ADDR wlsLossOut,
        const HierarchicalForecastMintReconcileTiling& tiling)
    {
        batchSize_ = tiling.batch_size;
        nTot_ = tiling.n_total;
        mBot_ = tiling.m_bottom;
        pgIters_ = tiling.pg_iters;
        regEps_ = tiling.reg_eps;
        nmElems_ = nTot_ * mBot_;
        mmElems_ = mBot_ * mBot_;

        const uint64_t bU64 = static_cast<uint64_t>(batchSize_);
        yHatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yHat), bU64 * nTot_);
        wInvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wInv), bU64 * nTot_);
        sumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumMat), nmElems_);
        yRecGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yRecOut), bU64 * nTot_);
        bBotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bBottomOut), bU64 * mBot_);
        lossGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wlsLossOut), bU64);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        LoadRow(sumBuf_.Get<float>(), sumGm_, 0U, nmElems_);
        pipe_barrier(PIPE_ALL);
        const uint32_t numTiles = (batchSize_ + kTile - 1U) / kTile;
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t tile = block; tile < numTiles; tile += blocks) {
            const uint32_t bStart = tile * kTile;
            const uint32_t rem = batchSize_ - bStart;
            const uint32_t count = rem < kTile ? rem : kTile;
            ProcessBatchTile(bStart, count);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(sumBuf_, kMaxNM * sizeof(float));
        pipe_.InitBuffer(ioBuf_, (kTile * kMaxN) * sizeof(float));
        pipe_.InitBuffer(yHatSoaBuf_, (kMaxN * kTile) * sizeof(float));
        pipe_.InitBuffer(wSoaBuf_, (kMaxN * kTile) * sizeof(float));
        pipe_.InitBuffer(yRecSoaBuf_, (kMaxN * kTile) * sizeof(float));
        pipe_.InitBuffer(hSoaBuf_, (kMaxMM * kTile) * sizeof(float));
        pipe_.InitBuffer(gSoaBuf_, (kMaxM * kTile) * sizeof(float));
        pipe_.InitBuffer(bSoaBuf_, (kMaxM * kTile) * sizeof(float));
        pipe_.InitBuffer(zSoaBuf_, (kMaxM * kTile) * sizeof(float));
        pipe_.InitBuffer(bPrevSoaBuf_, (kMaxM * kTile) * sizeof(float));
        pipe_.InitBuffer(gradSoaBuf_, (kMaxM * kTile) * sizeof(float));
        pipe_.InitBuffer(etaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(lossBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(onesBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, kTile * sizeof(float));
    }

    __aicore__ inline void ProcessBatchTile(uint32_t bStart, uint32_t count)
    {
        Duplicate(onesBuf_.Get<float>(), 1.0f, kTile);
        LoadTileInputs(bStart, count);
        BuildNormalEquations();
        SolveCholeskyWarmStart();
        RunFistaNonNegativeProjection();
        ReconstructAndStore(bStart, count);
    }

    __aicore__ inline void LoadTileInputs(uint32_t bStart, uint32_t count)
    {
        LocalTensor<float> io = ioBuf_.Get<float>();
        const uint64_t offBN = static_cast<uint64_t>(bStart) * nTot_;
        TransposeIn(yHatGm_, yHatSoaBuf_.Get<float>(), io, offBN, count, nTot_);
        TransposeIn(wInvGm_, wSoaBuf_.Get<float>(), io, offBN, count, nTot_);
    }

    __aicore__ inline void TransposeIn(
        const GlobalTensor<float>& gm, const LocalTensor<float>& soa,
        const LocalTensor<float>& io, uint64_t offset, uint32_t count, uint32_t width)
    {
        Duplicate(soa, 0.0f, width * kTile);
        pipe_barrier(PIPE_ALL);
        LoadRow(io, gm, offset, count * width);
        pipe_barrier(PIPE_ALL);
        __ubuf__ const float* inPtr = reinterpret_cast<__ubuf__ const float*>(io.GetPhyAddr());
        __ubuf__ float* sPtr = reinterpret_cast<__ubuf__ float*>(soa.GetPhyAddr());
        for (uint32_t b = 0U; b < count; ++b) {
            for (uint32_t idx = 0U; idx < width; ++idx) {
                sPtr[idx * kTile + b] = inPtr[b * width + idx];
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void BuildNormalEquations()
    {
        LocalTensor<float> wSoa = wSoaBuf_.Get<float>();
        LocalTensor<float> yHat = yHatSoaBuf_.Get<float>();
        LocalTensor<float> hSoa = hSoaBuf_.Get<float>();
        LocalTensor<float> gSoa = gSoaBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        __ubuf__ const float* sPtr = reinterpret_cast<__ubuf__ const float*>(sumBuf_.Get<float>().GetPhyAddr());

        for (uint32_t i = 0U; i < mBot_; ++i) {
            Duplicate(gSoa[i * kTile], 0.0f, kTile);
            pipe_barrier(PIPE_V);
            for (uint32_t n = 0U; n < nTot_; ++n) {
                const float sni = static_cast<float>(sPtr[n * mBot_ + i]);
                if (sni != 0.0f) {
                    Mul(tmp, wSoa[n * kTile], yHat[n * kTile], kTile);
                    pipe_barrier(PIPE_V);
                    Muls(tmp, tmp, sni, kTile);
                    pipe_barrier(PIPE_V);
                    Add(gSoa[i * kTile], gSoa[i * kTile], tmp, kTile);
                    pipe_barrier(PIPE_V);
                }
            }
            for (uint32_t j = i; j < mBot_; ++j) {
                AccumulateNormalEntry(i, j, wSoa, hSoa, tmp, sPtr);
            }
        }
    }

    __aicore__ inline void AccumulateNormalEntry(
        uint32_t i, uint32_t j, const LocalTensor<float>& wSoa,
        const LocalTensor<float>& hSoa, const LocalTensor<float>& tmp, __ubuf__ const float* sPtr)
    {
        LocalTensor<float> hIJ = hSoa[(i * mBot_ + j) * kTile];
        Duplicate(hIJ, (i == j) ? regEps_ : 0.0f, kTile);
        pipe_barrier(PIPE_V);
        for (uint32_t n = 0U; n < nTot_; ++n) {
            const float sw = static_cast<float>(sPtr[n * mBot_ + i]) * static_cast<float>(sPtr[n * mBot_ + j]);
            if (sw != 0.0f) {
                Muls(tmp, wSoa[n * kTile], sw, kTile);
                pipe_barrier(PIPE_V);
                Add(hIJ, hIJ, tmp, kTile);
                pipe_barrier(PIPE_V);
            }
        }
        if (i != j) {
            DataCopy(hSoa[(j * mBot_ + i) * kTile], hIJ, kTile);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline float FactorizeLaneCholesky(
        uint32_t lane, __ubuf__ const float* hPtr, float* L)
    {
        float frobSq = 0.0f;
        for (uint32_t i = 0U; i < mBot_; ++i) {
            for (uint32_t j = 0U; j < mBot_; ++j) {
                const float hij = static_cast<float>(hPtr[(i * mBot_ + j) * kTile + lane]);
                frobSq += hij * hij;
                if (j > i) {
                    continue;
                }
                float s = hij;
                for (uint32_t k = 0U; k < j; ++k) {
                    s -= L[i * mBot_ + k] * L[j * mBot_ + k];
                }
                L[i * mBot_ + j] = (i == j) ? sqrt(s > 1.0e-8f ? s : 1.0e-8f) : (s / L[j * mBot_ + j]);
            }
        }
        return frobSq;
    }

    __aicore__ inline void SolveCholeskyWarmStart()
    {
        pipe_barrier(PIPE_ALL);
        __ubuf__ const float* hPtr = reinterpret_cast<__ubuf__ const float*>(hSoaBuf_.Get<float>().GetPhyAddr());
        __ubuf__ const float* gPtr = reinterpret_cast<__ubuf__ const float*>(gSoaBuf_.Get<float>().GetPhyAddr());
        __ubuf__ float* bPtr = reinterpret_cast<__ubuf__ float*>(bSoaBuf_.Get<float>().GetPhyAddr());
        __ubuf__ float* etaPtr = reinterpret_cast<__ubuf__ float*>(etaBuf_.Get<float>().GetPhyAddr());

        for (uint32_t lane = 0U; lane < kTile; ++lane) {
            float L[kMaxM * kMaxM] = {0.0f};
            const float frobSq = FactorizeLaneCholesky(lane, hPtr, L);
            etaPtr[lane] = 1.0f / sqrt(frobSq > 1.0e-8f ? frobSq : 1.0e-8f);
            SolveCholeskyForwardBack(L, gPtr, bPtr, lane);
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void SolveCholeskyForwardBack(
        const float* L, __ubuf__ const float* gPtr, __ubuf__ float* bPtr, uint32_t lane)
    {
        float y[kMaxM] = {0.0f};
        for (uint32_t i = 0U; i < mBot_; ++i) {
            float s = static_cast<float>(gPtr[i * kTile + lane]);
            for (uint32_t k = 0U; k < i; ++k) {
                s -= L[i * mBot_ + k] * y[k];
            }
            y[i] = s / L[i * mBot_ + i];
        }
        float xSol[kMaxM] = {0.0f};
        for (int32_t i = static_cast<int32_t>(mBot_) - 1; i >= 0; --i) {
            float s = y[i];
            for (uint32_t k = static_cast<uint32_t>(i) + 1U; k < mBot_; ++k) {
                s -= L[k * mBot_ + i] * xSol[k];
            }
            xSol[i] = s / L[i * mBot_ + i];
        }
        for (uint32_t i = 0U; i < mBot_; ++i) {
            bPtr[i * kTile + lane] = xSol[i] > 0.0f ? xSol[i] : 0.0f;
        }
    }

    __aicore__ inline void RunFistaNonNegativeProjection()
    {
        LocalTensor<float> bVec = bSoaBuf_.Get<float>();
        LocalTensor<float> zVec = zSoaBuf_.Get<float>();
        LocalTensor<float> bPrev = bPrevSoaBuf_.Get<float>();
        LocalTensor<float> grad = gradSoaBuf_.Get<float>();
        LocalTensor<float> hSoa = hSoaBuf_.Get<float>();
        LocalTensor<float> gSoa = gSoaBuf_.Get<float>();
        LocalTensor<float> eta = etaBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();

        DataCopy(zVec, bVec, mBot_ * kTile);
        DataCopy(bPrev, bVec, mBot_ * kTile);
        pipe_barrier(PIPE_V);
        float tMom = 1.0f;
        for (uint32_t iter = 0U; iter < pgIters_; ++iter) {
            ComputeGradAndStep(zVec, bVec, bPrev, grad, hSoa, gSoa, eta, tmp, tMom);
        }
    }

    __aicore__ inline void ComputeGradAndStep(
        const LocalTensor<float>& zVec, const LocalTensor<float>& bVec,
        const LocalTensor<float>& bPrev, const LocalTensor<float>& grad,
        const LocalTensor<float>& hSoa, const LocalTensor<float>& gSoa,
        const LocalTensor<float>& eta, const LocalTensor<float>& tmp, float& tMom)
    {
        const float tNext = 0.5f * (1.0f + sqrt(1.0f + 4.0f * tMom * tMom));
        const float beta = (tMom - 1.0f) / tNext;
        tMom = tNext;
        DataCopy(bPrev, bVec, mBot_ * kTile);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0U; i < mBot_; ++i) {
            LocalTensor<float> gi = grad[i * kTile];
            Duplicate(gi, 0.0f, kTile);
            pipe_barrier(PIPE_V);
            for (uint32_t j = 0U; j < mBot_; ++j) {
                Mul(tmp, hSoa[(i * mBot_ + j) * kTile], zVec[j * kTile], kTile);
                pipe_barrier(PIPE_V);
                Add(gi, gi, tmp, kTile);
                pipe_barrier(PIPE_V);
            }
            Sub(gi, gi, gSoa[i * kTile], kTile);
            pipe_barrier(PIPE_V);
        }
        UpdatePrimalAndMomentum(zVec, bVec, bPrev, grad, eta, tmp, beta);
    }

    __aicore__ inline void UpdatePrimalAndMomentum(
        const LocalTensor<float>& zVec, const LocalTensor<float>& bVec,
        const LocalTensor<float>& bPrev, const LocalTensor<float>& grad,
        const LocalTensor<float>& eta, const LocalTensor<float>& tmp, float beta)
    {
        for (uint32_t i = 0U; i < mBot_; ++i) {
            Mul(tmp, eta, grad[i * kTile], kTile);
            pipe_barrier(PIPE_V);
            Sub(bVec[i * kTile], zVec[i * kTile], tmp, kTile);
            pipe_barrier(PIPE_V);
            Maxs(bVec[i * kTile], bVec[i * kTile], 0.0f, kTile);
            pipe_barrier(PIPE_V);
            Sub(tmp, bVec[i * kTile], bPrev[i * kTile], kTile);
            pipe_barrier(PIPE_V);
            Muls(tmp, tmp, beta, kTile);
            pipe_barrier(PIPE_V);
            Add(zVec[i * kTile], bVec[i * kTile], tmp, kTile);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void ReconstructAndStore(uint32_t bStart, uint32_t count)
    {
        LocalTensor<float> yRec = yRecSoaBuf_.Get<float>();
        LocalTensor<float> bVec = bSoaBuf_.Get<float>();
        LocalTensor<float> loss = lossBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        __ubuf__ const float* sPtr = reinterpret_cast<__ubuf__ const float*>(sumBuf_.Get<float>().GetPhyAddr());

        Duplicate(loss, 0.0f, kTile);
        pipe_barrier(PIPE_V);
        for (uint32_t n = 0U; n < nTot_; ++n) {
            LocalTensor<float> yn = yRec[n * kTile];
            Duplicate(yn, 0.0f, kTile);
            pipe_barrier(PIPE_V);
            for (uint32_t m = 0U; m < mBot_; ++m) {
                const float snm = static_cast<float>(sPtr[n * mBot_ + m]);
                if (snm != 0.0f) {
                    Muls(tmp, bVec[m * kTile], snm, kTile);
                    pipe_barrier(PIPE_V);
                    Add(yn, yn, tmp, kTile);
                    pipe_barrier(PIPE_V);
                }
            }
            Sub(tmp, yn, yHatSoaBuf_.Get<float>()[n * kTile], kTile);
            pipe_barrier(PIPE_V);
            Mul(tmp, tmp, tmp, kTile);
            pipe_barrier(PIPE_V);
            Mul(tmp, tmp, wSoaBuf_.Get<float>()[n * kTile], kTile);
            pipe_barrier(PIPE_V);
            Add(loss, loss, tmp, kTile);
            pipe_barrier(PIPE_V);
        }
        EmitTileOutputs(bStart, count);
    }

    __aicore__ inline void EmitTileOutputs(uint32_t bStart, uint32_t count)
    {
        LocalTensor<float> io = ioBuf_.Get<float>();
        pipe_barrier(PIPE_ALL);
        __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(io.GetPhyAddr());
        __ubuf__ const float* yPtr = reinterpret_cast<__ubuf__ const float*>(yRecSoaBuf_.Get<float>().GetPhyAddr());
        for (uint32_t b = 0U; b < count; ++b) {
            for (uint32_t n = 0U; n < nTot_; ++n) {
                outPtr[b * nTot_ + n] = yPtr[n * kTile + b];
            }
        }
        pipe_barrier(PIPE_ALL);
        StoreRow(yRecGm_, static_cast<uint64_t>(bStart) * nTot_, io, count * nTot_);
        pipe_barrier(PIPE_ALL);
        __ubuf__ const float* bPtr = reinterpret_cast<__ubuf__ const float*>(bSoaBuf_.Get<float>().GetPhyAddr());
        for (uint32_t b = 0U; b < count; ++b) {
            for (uint32_t m = 0U; m < mBot_; ++m) {
                outPtr[b * mBot_ + m] = bPtr[m * kTile + b];
            }
        }
        pipe_barrier(PIPE_ALL);
        StoreRow(bBotGm_, static_cast<uint64_t>(bStart) * mBot_, io, count * mBot_);
        StoreRow(lossGm_, bStart, lossBuf_.Get<float>(), count);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void LoadRow(
        const LocalTensor<float>& dst, const GlobalTensor<float>& src, uint64_t offset, uint32_t elements)
    {
        DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(dst, src[offset], params, pad);
    }

    __aicore__ inline void StoreRow(
        const GlobalTensor<float>& dst, uint64_t offset, const LocalTensor<float>& src, uint32_t elements)
    {
        DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(dst[offset], src, params);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> sumBuf_, ioBuf_, yHatSoaBuf_, wSoaBuf_, yRecSoaBuf_;
    TBuf<TPosition::VECCALC> hSoaBuf_, gSoaBuf_, bSoaBuf_, zSoaBuf_, bPrevSoaBuf_, gradSoaBuf_;
    TBuf<TPosition::VECCALC> etaBuf_, lossBuf_, onesBuf_, tmpBuf_;
    GlobalTensor<float> yHatGm_, wInvGm_, sumGm_, yRecGm_, bBotGm_, lossGm_;
    uint32_t batchSize_ = 0U, nTot_ = 0U, mBot_ = 0U, pgIters_ = 0U, nmElems_ = 0U, mmElems_ = 0U;
    float regEps_ = 1.0e-5f;
};

}  // namespace

extern "C" __global__ __aicore__ void hierarchical_forecast_mint_reconcile_kernel(
    GM_ADDR yHat, GM_ADDR wInv, GM_ADDR sumMat,
    GM_ADDR yRecOut, GM_ADDR bBottomOut, GM_ADDR wlsLossOut,
    HierarchicalForecastMintReconcileTiling tiling)
{
    HierarchicalForecastMintReconcileKernel kernel;
    kernel.Init(yHat, wInv, sumMat, yRecOut, bBottomOut, wlsLossOut, tiling);
    kernel.Process();
}
