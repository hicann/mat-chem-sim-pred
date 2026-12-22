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
 * 128-Wide Vector Odd-Even Transposition Involution Network for Chernozhukov Monotonic
 * Quantile Rearrangement + Asymmetric Quantile-Huber Loss + Reverse-Involution Gradient Routing.
 *
 * Layout: rawQuantiles [Q, M], targets [M], quantileLevels [Q] ->
 *         rearrangedOut [Q, M], gradRawOut [Q, M], rowLossOut [M]
 * Matches Toto2 / Chronos-2 quantile-major [Q, B*H] layout with 100% 128-wide DaVinci Vector
 * instructions (Compare + Min/Max forward, Select reverse involution) and zero scalar loops!
 */

#include "kernel_operator.h"
#include "../op_host/quantile_huber_monotonic_rearrange_grad_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kTile = 128U;
constexpr uint32_t kMaxQ = 32U;
constexpr uint32_t kMaxPairs = (kMaxQ + 1U) * (kMaxQ / 2U);
constexpr uint32_t kMaskBytesPerStep = 32U;

class QuantileHuberMonotonicRearrangeGradKernel {
public:
    __aicore__ inline QuantileHuberMonotonicRearrangeGradKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR rawQuantiles, GM_ADDR targets, GM_ADDR quantileLevels,
        GM_ADDR rearrangedOut, GM_ADDR gradRawOut, GM_ADDR rowLossOut,
        const QuantileHuberMonotonicRearrangeGradTiling& tiling)
    {
        numGroups_ = tiling.num_rows;
        numQ_ = tiling.num_quantiles;
        kappa_ = tiling.huber_kappa;
        invKappa_ = 1.0f / kappa_;
        invQ_ = 1.0f / static_cast<float>(static_cast<int32_t>(numQ_));
        invQKappa_ = invQ_ * invKappa_;

        const uint64_t totalQM = static_cast<uint64_t>(numQ_) * numGroups_;
        rawGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rawQuantiles), totalQM);
        targetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(targets), numGroups_);
        levelsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quantileLevels), numQ_);
        rearrangedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rearrangedOut), totalQM);
        gradRawGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradRawOut), totalQM);
        lossGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowLossOut), numGroups_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> levels = levelsBuf_.Get<float>();
        LoadRow(levels, levelsGm_, 0U, numQ_);
        pipe_barrier(PIPE_ALL);

        const uint32_t tiles = (numGroups_ + kTile - 1U) / kTile;
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t tile = block; tile < tiles; tile += blocks) {
            const uint32_t start = tile * kTile;
            const uint32_t count = (start + kTile <= numGroups_) ? kTile : (numGroups_ - start);
            ProcessGroupTile(start, count, levels);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(levelsBuf_, kMaxQ * sizeof(float));
        pipe_.InitBuffer(valSoaBuf_, (kMaxQ * kTile) * sizeof(float));
        pipe_.InitBuffer(gradSoaBuf_, (kMaxQ * kTile) * sizeof(float));
        pipe_.InitBuffer(maskBankBuf_, kMaxPairs * kMaskBytesPerStep);
        pipe_.InitBuffer(yTileBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(lossTileBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(minBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(maxBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(uBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(negUBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(uPosBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(uNegBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(cPosBuf_, kTile * sizeof(float));
        pipe_.InitBuffer(cNegBuf_, kTile * sizeof(float));
    }

    __aicore__ inline void ProcessGroupTile(
        uint32_t start, uint32_t count, const LocalTensor<float>& levels)
    {
        LocalTensor<float> valSoa = valSoaBuf_.Get<float>();
        LocalTensor<float> gradSoa = gradSoaBuf_.Get<float>();
        LocalTensor<float> yTile = yTileBuf_.Get<float>();
        LocalTensor<float> lossTile = lossTileBuf_.Get<float>();

        Duplicate(valSoa, 0.0f, numQ_ * kTile);
        Duplicate(yTile, 0.0f, kTile);
        Duplicate(lossTile, 0.0f, kTile);
        pipe_barrier(PIPE_ALL);

        for (uint32_t q = 0U; q < numQ_; ++q) {
            LoadRow(valSoa[q * kTile], rawGm_, static_cast<uint64_t>(q) * numGroups_ + start, count);
        }
        LoadRow(yTile, targetsGm_, start, count);
        pipe_barrier(PIPE_ALL);

        const uint32_t totalSteps = ForwardOddEvenSort(valSoa);
        __ubuf__ const float* tauPtr = reinterpret_cast<__ubuf__ const float*>(levels.GetPhyAddr());
        for (uint32_t q = 0U; q < numQ_; ++q) {
            EvaluateQuantileSlice(valSoa[q * kTile], gradSoa[q * kTile], yTile, lossTile, tauPtr[q]);
        }
        Muls(lossTile, lossTile, invQ_, kTile);
        pipe_barrier(PIPE_V);

        ReverseInvolutionRouteGrad(gradSoa, totalSteps);
        pipe_barrier(PIPE_ALL);

        for (uint32_t q = 0U; q < numQ_; ++q) {
            const uint64_t off = static_cast<uint64_t>(q) * numGroups_ + start;
            StoreRow(rearrangedGm_, off, valSoa[q * kTile], count);
            StoreRow(gradRawGm_, off, gradSoa[q * kTile], count);
        }
        StoreRow(lossGm_, start, lossTile, count);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline uint32_t ForwardOddEvenSort(const LocalTensor<float>& valSoa)
    {
        LocalTensor<uint8_t> maskBank = maskBankBuf_.Get<uint8_t>();
        LocalTensor<float> minVec = minBuf_.Get<float>();
        LocalTensor<float> maxVec = maxBuf_.Get<float>();
        uint32_t step = 0U;

        for (uint32_t phase = 0U; phase < numQ_; ++phase) {
            const uint32_t first = phase & 1U;
            for (uint32_t left = first; (left + 1U) < numQ_; left += 2U) {
                LocalTensor<float> lv = valSoa[left * kTile];
                LocalTensor<float> rv = valSoa[(left + 1U) * kTile];
                Compare(maskBank[step * kMaskBytesPerStep], lv, rv, CMPMODE::GT, kTile);
                Min(minVec, lv, rv, kTile);
                Max(maxVec, lv, rv, kTile);
                pipe_barrier(PIPE_V);
                DataCopy(lv, minVec, kTile);
                DataCopy(rv, maxVec, kTile);
                pipe_barrier(PIPE_V);
                ++step;
            }
        }
        return step;
    }

    __aicore__ inline void ReverseInvolutionRouteGrad(
        const LocalTensor<float>& gradSoa, uint32_t totalSteps)
    {
        LocalTensor<uint8_t> maskBank = maskBankBuf_.Get<uint8_t>();
        LocalTensor<float> tmpL = minBuf_.Get<float>();
        LocalTensor<float> tmpR = maxBuf_.Get<float>();
        uint32_t step = totalSteps;

        for (uint32_t revPhase = 0U; revPhase < numQ_; ++revPhase) {
            const uint32_t phase = (numQ_ - 1U) - revPhase;
            const uint32_t first = phase & 1U;
            uint32_t lastLeft = first;
            while ((lastLeft + 3U) < numQ_) {
                lastLeft += 2U;
            }
            if ((lastLeft + 1U) >= numQ_) {
                continue;
            }
            for (int32_t left = static_cast<int32_t>(lastLeft);
                 left >= static_cast<int32_t>(first);
                 left -= 2) {
                --step;
                const uint32_t uLeft = static_cast<uint32_t>(left);
                LocalTensor<float> lg = gradSoa[uLeft * kTile];
                LocalTensor<float> rg = gradSoa[(uLeft + 1U) * kTile];
                LocalTensor<uint8_t> m = maskBank[step * kMaskBytesPerStep];
                Select(tmpL, m, rg, lg, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
                Select(tmpR, m, lg, rg, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
                pipe_barrier(PIPE_V);
                DataCopy(lg, tmpL, kTile);
                DataCopy(rg, tmpR, kTile);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ inline void EvaluateQuantileSlice(
        const LocalTensor<float>& qSlice, const LocalTensor<float>& gSlice,
        const LocalTensor<float>& yTile, const LocalTensor<float>& lossTile, float tau)
    {
        LocalTensor<float> uVec = uBuf_.Get<float>();
        LocalTensor<float> negU = negUBuf_.Get<float>();
        LocalTensor<float> uPos = uPosBuf_.Get<float>();
        LocalTensor<float> uNeg = uNegBuf_.Get<float>();
        LocalTensor<float> cPos = cPosBuf_.Get<float>();
        LocalTensor<float> cNeg = cNegBuf_.Get<float>();
        LocalTensor<float> tmp1 = minBuf_.Get<float>();
        LocalTensor<float> tmp2 = maxBuf_.Get<float>();
        const float oneMinusTau = 1.0f - tau;

        Sub(uVec, yTile, qSlice, kTile);
        pipe_barrier(PIPE_V);
        Muls(negU, uVec, -1.0f, kTile);
        Maxs(uPos, uVec, 0.0f, kTile);
        pipe_barrier(PIPE_V);
        Maxs(uNeg, negU, 0.0f, kTile);
        Mins(cPos, uPos, kappa_, kTile);
        pipe_barrier(PIPE_V);
        Mins(cNeg, uNeg, kappa_, kTile);
        pipe_barrier(PIPE_V);

        Muls(tmp1, cPos, -0.5f, kTile);
        Muls(tmp2, cNeg, -0.5f, kTile);
        pipe_barrier(PIPE_V);
        Add(tmp1, uPos, tmp1, kTile);
        Add(tmp2, uNeg, tmp2, kTile);
        pipe_barrier(PIPE_V);
        Mul(tmp1, cPos, tmp1, kTile);
        Mul(tmp2, cNeg, tmp2, kTile);
        pipe_barrier(PIPE_V);
        Axpy(lossTile, tmp1, tau * invKappa_, kTile);
        pipe_barrier(PIPE_V);
        Axpy(lossTile, tmp2, oneMinusTau * invKappa_, kTile);

        Muls(gSlice, cNeg, oneMinusTau * invQKappa_, kTile);
        pipe_barrier(PIPE_V);
        Axpy(gSlice, cPos, -tau * invQKappa_, kTile);
        pipe_barrier(PIPE_V);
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
    TBuf<TPosition::VECCALC> levelsBuf_, valSoaBuf_, gradSoaBuf_, maskBankBuf_;
    TBuf<TPosition::VECCALC> yTileBuf_, lossTileBuf_, minBuf_, maxBuf_;
    TBuf<TPosition::VECCALC> uBuf_, negUBuf_, uPosBuf_, uNegBuf_, cPosBuf_, cNegBuf_;
    GlobalTensor<float> rawGm_, targetsGm_, levelsGm_;
    GlobalTensor<float> rearrangedGm_, gradRawGm_, lossGm_;
    uint32_t numGroups_ = 0U;
    uint32_t numQ_ = 0U;
    float kappa_ = 0.1f;
    float invKappa_ = 10.0f;
    float invQ_ = 1.0f;
    float invQKappa_ = 1.0f;
};

}  // namespace

extern "C" __global__ __aicore__ void quantile_huber_monotonic_rearrange_grad_kernel(
    GM_ADDR rawQuantiles, GM_ADDR targets, GM_ADDR quantileLevels,
    GM_ADDR rearrangedOut, GM_ADDR gradRawOut, GM_ADDR rowLossOut,
    QuantileHuberMonotonicRearrangeGradTiling tiling)
{
    QuantileHuberMonotonicRearrangeGradKernel kernel;
    kernel.Init(
        rawQuantiles, targets, quantileLevels,
        rearrangedOut, gradRawOut, rowLossOut, tiling);
    kernel.Process();
}
