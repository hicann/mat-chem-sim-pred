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
 * 64-Wide Channel-SIMD Damped Theta / SES-Drift Sequential Scan & Multi-Horizon Forecast Kernel.
 *
 * Keeps SES level l_t, smoothing factor alpha, drift slope b_theta, and Kahan MSE accumulator
 * resident in Unified Buffer across all T sequential steps over [T, C] series, then emits H
 * damped-drift Theta forecast horizons without intermediate global-memory roundtrips.
 */

#include "kernel_operator.h"
#include "../op_host/theta_ses_drift_scan_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kTile = 64U;

class ThetaSesDriftScanKernel {
public:
    __aicore__ inline ThetaSesDriftScanKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR ySeq, GM_ADDR lInit, GM_ADDR alpha, GM_ADDR driftSlope,
        GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR mseOut,
        const ThetaSesDriftScanTiling& tiling)
    {
        seqLen_ = tiling.seq_len;
        channels_ = tiling.channels;
        horizon_ = tiling.horizon;
        phi_ = tiling.phi_damp;
        thetaWeight_ = tiling.theta_weight;
        invSeqLen_ = tiling.inv_seq_len;

        const uint64_t tcU64 = static_cast<uint64_t>(seqLen_) * channels_;
        const uint64_t hcU64 = static_cast<uint64_t>(horizon_) * channels_;
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ySeq), tcU64);
        lInitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lInit), channels_);
        alphaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), channels_);
        slopeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(driftSlope), channels_);
        fittedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fittedOut), tcU64);
        forecastGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(forecastOut), hcU64);
        mseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mseOut), channels_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        const uint32_t numTiles = (channels_ + kTile - 1U) / kTile;
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t tile = block; tile < numTiles; tile += blocks) {
            const uint32_t cStart = tile * kTile;
            const uint32_t rem = channels_ - cStart;
            const uint32_t count = rem < kTile ? rem : kTile;
            ProcessChannelTile(cStart, count);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(yBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(levelBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(alphaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(oneMinusAlphaBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(slopeBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(fittedBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(errBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(sumBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(compBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(corrBuf_, kTile * sizeof(float));
    }

    __aicore__ inline void ProcessChannelTile(uint32_t cStart, uint32_t count)
    {
        LoadTileInit(cStart, count);
        ScanSequentialSeries(cStart, count);
        EmitMseAndForecast(cStart, count);
    }

    __aicore__ inline void LoadTileInit(uint32_t cStart, uint32_t count)
    {
        LocalTensor<float> level = levelBuf_.Get<float>();
        LocalTensor<float> alpha = alphaBuf_.Get<float>();
        LocalTensor<float> oma = oneMinusAlphaBuf_.Get<float>();
        LocalTensor<float> slope = slopeBuf_.Get<float>();

        Duplicate(level, 0.0f, kTile);
        Duplicate(alpha, 0.0f, kTile);
        Duplicate(slope, 0.0f, kTile);
        Duplicate(sumBuf_.Get<float>(), 0.0f, kTile);
        Duplicate(compBuf_.Get<float>(), 0.0f, kTile);
        pipe_barrier(PIPE_ALL);

        LoadRow(level, lInitGm_, cStart, count);
        LoadRow(alpha, alphaGm_, cStart, count);
        LoadRow(slope, slopeGm_, cStart, count);
        pipe_barrier(PIPE_ALL);

        Duplicate(oma, 1.0f, kTile);
        pipe_barrier(PIPE_V);
        Sub(oma, oma, alpha, kTile);
        Muls(slope, slope, thetaWeight_, kTile);
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void ScanSequentialSeries(uint32_t cStart, uint32_t count)
    {
        LocalTensor<float> y = yBuf_.Get<float>();
        LocalTensor<float> level = levelBuf_.Get<float>();
        LocalTensor<float> alpha = alphaBuf_.Get<float>();
        LocalTensor<float> oma = oneMinusAlphaBuf_.Get<float>();
        LocalTensor<float> fitted = fittedBuf_.Get<float>();
        LocalTensor<float> err = errBuf_.Get<float>();
        LocalTensor<float> sum = sumBuf_.Get<float>();
        LocalTensor<float> comp = compBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<float> corr = corrBuf_.Get<float>();

        for (uint32_t t = 0U; t < seqLen_; ++t) {
            const uint64_t off = static_cast<uint64_t>(t) * channels_ + cStart;
            LoadRow(y, yGm_, off, count);
            DataCopy(fitted, level, kTile);
            pipe_barrier(PIPE_ALL);
            AccumulateKahanMse(y, fitted, err, sum, comp, corr, tmp);
            Mul(level, oma, level, kTile);
            Mul(tmp, alpha, y, kTile);
            pipe_barrier(PIPE_V);
            Add(level, level, tmp, kTile);
            pipe_barrier(PIPE_ALL);
            StoreRow(fittedGm_, off, fitted, count);
            pipe_barrier(PIPE_ALL);
        }
    }

    __aicore__ inline void AccumulateKahanMse(
        const LocalTensor<float>& y, const LocalTensor<float>& fitted,
        const LocalTensor<float>& err, const LocalTensor<float>& sum,
        const LocalTensor<float>& comp, const LocalTensor<float>& corr,
        const LocalTensor<float>& tmp)
    {
        Sub(err, y, fitted, kTile);
        pipe_barrier(PIPE_V);
        Mul(err, err, err, kTile);
        pipe_barrier(PIPE_V);
        Sub(corr, err, comp, kTile);
        pipe_barrier(PIPE_V);
        Add(tmp, sum, corr, kTile);
        pipe_barrier(PIPE_V);
        Sub(comp, tmp, sum, kTile);
        pipe_barrier(PIPE_V);
        Sub(comp, comp, corr, kTile);
        DataCopy(sum, tmp, kTile);
    }

    __aicore__ inline void EmitMseAndForecast(uint32_t cStart, uint32_t count)
    {
        LocalTensor<float> sum = sumBuf_.Get<float>();
        LocalTensor<float> level = levelBuf_.Get<float>();
        LocalTensor<float> slope = slopeBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<float> fcst = fittedBuf_.Get<float>();

        Muls(sum, sum, invSeqLen_, kTile);
        pipe_barrier(PIPE_ALL);
        StoreRow(mseGm_, cStart, sum, count);
        pipe_barrier(PIPE_ALL);

        float powPhi = 1.0f;
        float cumPhi = 0.0f;
        for (uint32_t h = 0U; h < horizon_; ++h) {
            powPhi *= phi_;
            cumPhi += powPhi;
            Muls(tmp, slope, cumPhi, kTile);
            pipe_barrier(PIPE_V);
            Add(fcst, level, tmp, kTile);
            pipe_barrier(PIPE_ALL);
            StoreRow(forecastGm_, static_cast<uint64_t>(h) * channels_ + cStart, fcst, count);
            pipe_barrier(PIPE_ALL);
        }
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
    TBuf<TPosition::VECCALC> yBuf_, levelBuf_, alphaBuf_, oneMinusAlphaBuf_, slopeBuf_;
    TBuf<TPosition::VECCALC> fittedBuf_, errBuf_, sumBuf_, compBuf_, tmpBuf_, corrBuf_;
    GlobalTensor<float> yGm_, lInitGm_, alphaGm_, slopeGm_, fittedGm_, forecastGm_, mseGm_;
    uint32_t seqLen_ = 0U, channels_ = 0U, horizon_ = 0U;
    float phi_ = 0.92f, thetaWeight_ = 0.5f, invSeqLen_ = 1.0f;
};

}  // namespace

extern "C" __global__ __aicore__ void theta_ses_drift_scan_kernel(
    GM_ADDR ySeq, GM_ADDR lInit, GM_ADDR alpha, GM_ADDR driftSlope,
    GM_ADDR fittedOut, GM_ADDR forecastOut, GM_ADDR mseOut,
    ThetaSesDriftScanTiling tiling)
{
    ThetaSesDriftScanKernel kernel;
    kernel.Init(ySeq, lInit, alpha, driftSlope, fittedOut, forecastOut, mseOut, tiling);
    kernel.Process();
}
