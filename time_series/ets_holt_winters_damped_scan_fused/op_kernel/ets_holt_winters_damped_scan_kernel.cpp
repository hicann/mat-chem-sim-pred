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
 * 64-Wide Series-Major [T, C] UB Ring-Buffer Damped Additive Holt-Winters ETS(A, Ad, A)
 * State-Space Triple Exponential Smoothing + Multi-Horizon Forecast + Innovation SSE Kernel.
 */

#include "kernel_operator.h"
#include "../op_host/ets_holt_winters_damped_scan_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kTile = 64U;
constexpr uint32_t kMaxSeason = 32U;

class EtsHoltWintersDampedScanKernel {
public:
    __aicore__ inline EtsHoltWintersDampedScanKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR seriesY, GM_ADDR initLevel, GM_ADDR initTrend, GM_ADDR initSeason,
        GM_ADDR alphaParam, GM_ADDR betaParam, GM_ADDR gammaParam, GM_ADDR phiParam,
        GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR sseOut,
        const EtsHoltWintersDampedScanTiling& tiling)
    {
        seqLen_ = tiling.seq_len;
        numSeries_ = tiling.num_series;
        seasonLen_ = tiling.season_len;
        horizon_ = tiling.horizon;
        invSeqLen_ = 1.0f / static_cast<float>(static_cast<int32_t>(seqLen_));

        const uint64_t totalTC = static_cast<uint64_t>(seqLen_) * numSeries_;
        const uint64_t totalMC = static_cast<uint64_t>(seasonLen_) * numSeries_;
        const uint64_t totalHC = static_cast<uint64_t>(horizon_) * numSeries_;

        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(seriesY), totalTC);
        l0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initLevel), numSeries_);
        b0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initTrend), numSeries_);
        s0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initSeason), totalMC);
        alphaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alphaParam), numSeries_);
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaParam), numSeries_);
        gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaParam), numSeries_);
        phiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(phiParam), numSeries_);

        fittedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fittedOut), totalTC);
        forecastGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(forecastOut), totalHC);
        sseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sseOut), numSeries_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        const uint32_t numTiles = (numSeries_ + kTile - 1U) / kTile;
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t tile = block; tile < numTiles; tile += blocks) {
            const uint32_t cStart = tile * kTile;
            const uint32_t rem = numSeries_ - cStart;
            const uint32_t count = rem < kTile ? rem : kTile;
            ProcessSeriesTile(cStart, count);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(levelBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(trendBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(seasonRingBuf_, (kMaxSeason * kTile) * sizeof(float));
        pipe_.InitBuffer(alphaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(betaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(gammaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(phiBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(phiCumBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(phiPowBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(yStepBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(fitStepBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(errBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(sseBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(sseCompBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(tmp1Buf_, kTile * sizeof(float));
        pipe_.InitBuffer(tmp2Buf_, kTile * sizeof(float));
        pipe_.InitBuffer(tmp3Buf_, kTile * sizeof(float));
    }

    __aicore__ inline void ProcessSeriesTile(uint32_t cStart, uint32_t count)
    {
        LoadInitialStates(cStart, count);
        for (uint32_t t = 0U; t < seqLen_; ++t) {
            RunSingleStep(t, cStart, count);
        }
        Muls(sseBuf_.Get<float>(), sseBuf_.Get<float>(), invSeqLen_, kTile);
        pipe_barrier(PIPE_V);
        EmitMultiHorizonForecasts(cStart, count);
        StoreRow(sseGm_, cStart, sseBuf_.Get<float>(), count);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void LoadInitialStates(uint32_t cStart, uint32_t count)
    {
        LocalTensor<float> seasonRing = seasonRingBuf_.Get<float>();
        Duplicate(levelBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(trendBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(seasonRing, 0.0f, seasonLen_ * kTile);
        Duplicate(alphaBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(betaBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(gammaBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(phiBuf_.Get<float>(), 1.0f, kTile);
        Duplicate(sseBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(sseCompBuf_.Get<float>(), 0.0f, kTile);
        pipe_barrier(PIPE_ALL);

        LoadRow(levelBuf_.Get<float>(), l0Gm_, cStart, count);
        LoadRow(trendBuf_.Get<float>(), b0Gm_, cStart, count);
        LoadRow(alphaBuf_.Get<float>(), alphaGm_, cStart, count);
        LoadRow(betaBuf_.Get<float>(), betaGm_, cStart, count);
        LoadRow(gammaBuf_.Get<float>(), gammaGm_, cStart, count);
        LoadRow(phiBuf_.Get<float>(), phiGm_, cStart, count);
        for (uint32_t m = 0U; m < seasonLen_; ++m) {
            LoadRow(seasonRing[m * kTile], s0Gm_, static_cast<uint64_t>(m) * numSeries_ + cStart, count);
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void RunSingleStep(uint32_t t, uint32_t cStart, uint32_t count)
    {
        const uint64_t offTC = static_cast<uint64_t>(t) * numSeries_ + cStart;
        const uint32_t ringSlot = t % seasonLen_;

        LocalTensor<float> level = levelBuf_.Get<float>();
        LocalTensor<float> trend = trendBuf_.Get<float>();
        LocalTensor<float> sSlot = seasonRingBuf_.Get<float>()[ringSlot * kTile];
        LocalTensor<float> yStep = yStepBuf_.Get<float>();
        LocalTensor<float> fitStep = fitStepBuf_.Get<float>();
        LocalTensor<float> err = errBuf_.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf_.Get<float>();
        LocalTensor<float> tmp2 = tmp2Buf_.Get<float>();

        Duplicate(yStep, 0.0f, kTile);
        pipe_barrier(PIPE_ALL);
        LoadRow(yStep, yGm_, offTC, count);
        pipe_barrier(PIPE_ALL);

        Mul(tmp1, phiBuf_.Get<float>(), trend, kTile);
        pipe_barrier(PIPE_V);
        Add(tmp1, level, tmp1, kTile);
        pipe_barrier(PIPE_V);
        Add(fitStep, tmp1, sSlot, kTile);
        pipe_barrier(PIPE_V);
        Sub(err, yStep, fitStep, kTile);
        pipe_barrier(PIPE_V);

        Mul(tmp2, alphaBuf_.Get<float>(), err, kTile);
        Mul(trend, phiBuf_.Get<float>(), trend, kTile);
        pipe_barrier(PIPE_V);
        Add(level, tmp1, tmp2, kTile);
        Mul(tmp2, betaBuf_.Get<float>(), err, kTile);
        pipe_barrier(PIPE_V);
        Add(trend, trend, tmp2, kTile);
        Mul(tmp2, gammaBuf_.Get<float>(), err, kTile);
        pipe_barrier(PIPE_V);
        Add(sSlot, sSlot, tmp2, kTile);
        Mul(tmp2, err, err, kTile);
        pipe_barrier(PIPE_V);
        Sub(tmp2, tmp2, sseCompBuf_.Get<float>(), kTile);
        pipe_barrier(PIPE_V);
        Add(tmp3Buf_.Get<float>(), sseBuf_.Get<float>(), tmp2, kTile);
        pipe_barrier(PIPE_V);
        Sub(sseCompBuf_.Get<float>(), tmp3Buf_.Get<float>(), sseBuf_.Get<float>(), kTile);
        pipe_barrier(PIPE_V);
        Sub(sseCompBuf_.Get<float>(), sseCompBuf_.Get<float>(), tmp2, kTile);
        DataCopy(sseBuf_.Get<float>(), tmp3Buf_.Get<float>(), kTile);
        pipe_barrier(PIPE_ALL);

        StoreRow(fittedGm_, offTC, fitStep, count);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void EmitMultiHorizonForecasts(uint32_t cStart, uint32_t count)
    {
        LocalTensor<float> level = levelBuf_.Get<float>();
        LocalTensor<float> trend = trendBuf_.Get<float>();
        LocalTensor<float> phi = phiBuf_.Get<float>();
        LocalTensor<float> phiPow = phiPowBuf_.Get<float>();
        LocalTensor<float> phiCum = phiCumBuf_.Get<float>();
        LocalTensor<float> fitStep = fitStepBuf_.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf_.Get<float>();
        LocalTensor<float> seasonRing = seasonRingBuf_.Get<float>();

        DataCopy(phiPow, phi, kTile);
        Duplicate(phiCum, 0.0f, kTile);
        pipe_barrier(PIPE_V);

        for (uint32_t h = 0U; h < horizon_; ++h) {
            const uint32_t ringSlot = (seqLen_ + h) % seasonLen_;
            Add(phiCum, phiCum, phiPow, kTile);
            pipe_barrier(PIPE_V);
            Mul(tmp1, phiCum, trend, kTile);
            Mul(phiPow, phiPow, phi, kTile);
            pipe_barrier(PIPE_V);
            Add(fitStep, level, tmp1, kTile);
            pipe_barrier(PIPE_V);
            Add(fitStep, fitStep, seasonRing[ringSlot * kTile], kTile);
            pipe_barrier(PIPE_ALL);
            StoreRow(forecastGm_, static_cast<uint64_t>(h) * numSeries_ + cStart, fitStep, count);
            pipe_barrier(PIPE_ALL);
        }
    }

    __aicore__ inline void LoadRow(
        const LocalTensor<float>& dst, const GlobalTensor<float>& src,
        uint64_t offset, uint32_t elements)
    {
        DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(dst, src[offset], params, pad);
    }

    __aicore__ inline void StoreRow(
        const GlobalTensor<float>& dst, uint64_t offset,
        const LocalTensor<float>& src, uint32_t elements)
    {
        DataCopyExtParams params{1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(dst[offset], src, params);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> levelBuf_, trendBuf_, seasonRingBuf_;
    TBuf<TPosition::VECCALC> alphaBuf_, betaBuf_, gammaBuf_, phiBuf_, phiCumBuf_, phiPowBuf_;
    TBuf<TPosition::VECCALC> yStepBuf_, fitStepBuf_, errBuf_, sseBuf_, sseCompBuf_, tmp1Buf_, tmp2Buf_, tmp3Buf_;
    GlobalTensor<float> yGm_, l0Gm_, b0Gm_, s0Gm_, alphaGm_, betaGm_, gammaGm_, phiGm_;
    GlobalTensor<float> fittedGm_, forecastGm_, sseGm_;
    uint32_t seqLen_ = 0U;
    uint32_t numSeries_ = 0U;
    uint32_t seasonLen_ = 0U;
    uint32_t horizon_ = 0U;
    float invSeqLen_ = 1.0f;
};

}  // namespace

extern "C" __global__ __aicore__ void ets_holt_winters_damped_scan_kernel(
    GM_ADDR seriesY, GM_ADDR initLevel, GM_ADDR initTrend, GM_ADDR initSeason,
    GM_ADDR alphaParam, GM_ADDR betaParam, GM_ADDR gammaParam, GM_ADDR phiParam,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR sseOut,
    EtsHoltWintersDampedScanTiling tiling)
{
    EtsHoltWintersDampedScanKernel kernel;
    kernel.Init(
        seriesY, initLevel, initTrend, initSeason,
        alphaParam, betaParam, gammaParam, phiParam,
        fittedOut, forecastOut, sseOut, tiling);
    kernel.Process();
}
