/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#ifndef BATCHED_KALMAN_FILTER_ROLLOUT_OPP
#include "../op_host/batched_kalman_filter_rollout_tiling.h"
#endif

using namespace AscendC;

namespace {
constexpr uint32_t kMaxDx = 4U;
constexpr uint32_t kMaxDz = 2U;
constexpr uint32_t kMaxDu = 2U;

class BatchedKalmanFilterRolloutKernel {
public:
    __aicore__ inline BatchedKalmanFilterRolloutKernel() = default;

    template <typename Tiling>
    __aicore__ inline void Init(
        GM_ADDR z, GM_ADDR u, GM_ADDR x0, GM_ADDR P0,
        GM_ADDR FMat, GM_ADDR BMat, GM_ADDR HMat, GM_ADDR QMat, GM_ADDR RMat,
        GM_ADDR xOut, GM_ADDR POut,
        const Tiling& tiling)
    {
        batchSize_ = tiling.batch_size;
        seqLen_ = tiling.seq_len;
        dx_ = tiling.d_x;
        dz_ = tiling.d_z;
        du_ = tiling.d_u;

        uint64_t totalSteps = static_cast<uint64_t>(batchSize_) * seqLen_;

        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z), totalSteps * dz_);
        if (du_ > 0) {
            uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u), totalSteps * du_);
        }
        x0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x0), static_cast<uint64_t>(batchSize_) * dx_);
        p0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(P0), static_cast<uint64_t>(batchSize_) * dx_ * dx_);

        fGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(FMat), dx_ * dx_);
        if (du_ > 0) {
            bMatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(BMat), dx_ * du_);
        }
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(HMat), dz_ * dx_);
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(QMat), dx_ * dx_);
        rGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(RMat), dz_ * dz_);

        xOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xOut), totalSteps * dx_);
        pOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(POut), totalSteps * dx_ * dx_);

        pipe_.InitBuffer(xBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(pBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(fBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(bMatBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(hBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(qBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(rBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(zBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(uBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(outXBuf_, 32U * sizeof(float));
        pipe_.InitBuffer(outPBuf_, 32U * sizeof(float));
    }

    struct Scratch {
        float xPred[kMaxDx];
        float pPred[kMaxDx * kMaxDx];
        float mMat[kMaxDx * kMaxDx];
        float apMat[kMaxDx * kMaxDx];
        float yInnov[kMaxDz];
        float sMat[kMaxDz * kMaxDz];
        float sInv[kMaxDz * kMaxDz];
        float pht[kMaxDx * kMaxDz];
        float kGain[kMaxDx * kMaxDz];
    };

    __aicore__ inline void Process()
    {
        LocalTensor<float> fUb = fBuf_.Get<float>();
        LocalTensor<float> bMatUb = bMatBuf_.Get<float>();
        LocalTensor<float> hUb = hBuf_.Get<float>();
        LocalTensor<float> qUb = qBuf_.Get<float>();
        LocalTensor<float> rUb = rBuf_.Get<float>();
        // Load static system dynamics matrices into UB
        LoadRow(fUb, fGm_, 0U, dx_ * dx_);
        if (du_ > 0) {
            LoadRow(bMatUb, bMatGm_, 0U, dx_ * du_);
        }
        LoadRow(hUb, hGm_, 0U, dz_ * dx_);
        LoadRow(qUb, qGm_, 0U, dx_ * dx_);
        LoadRow(rUb, rGm_, 0U, dz_ * dz_);
        pipe_barrier(PIPE_ALL);

        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t b = block; b < batchSize_; b += blocks) {
            ProcessBatch(b);
        }
    }

    __aicore__ inline void ProcessBatch(uint32_t b)
    {
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> pUb = pBuf_.Get<float>();
        // Load initial state x0 and covariance P0 for batch b
        LoadRow(xUb, x0Gm_, static_cast<uint64_t>(b) * dx_, dx_);
        LoadRow(pUb, p0Gm_, static_cast<uint64_t>(b) * dx_ * dx_, dx_ * dx_);
        pipe_barrier(PIPE_ALL);

        for (uint32_t t = 0U; t < seqLen_; ++t) {
            ProcessStep(b, t);
        }
    }

    __aicore__ inline void ProcessStep(uint32_t b, uint32_t t)
    {
        LocalTensor<float> zUb = zBuf_.Get<float>();
        LocalTensor<float> uUb = uBuf_.Get<float>();
        LocalTensor<float> outXUb = outXBuf_.Get<float>();
        LocalTensor<float> outPUb = outPBuf_.Get<float>();
        Scratch scratch;
        const uint64_t zOffset = (static_cast<uint64_t>(b) * seqLen_ + t) * dz_;
        LoadRow(zUb, zGm_, zOffset, dz_);
        if (du_ > 0) {
            const uint64_t uOffset = (static_cast<uint64_t>(b) * seqLen_ + t) * du_;
            LoadRow(uUb, uGm_, uOffset, du_);
        }
        pipe_barrier(PIPE_ALL);

        PredictState(scratch);
        PredictCovariance(scratch);
        Innovation(scratch);
        CrossCovariance(scratch);
        InnovationCovariance(scratch);
        InvertInnovation(scratch);
        Gain(scratch);
        UpdateState(scratch);
        UpdateCovariance(scratch);
        pipe_barrier(PIPE_ALL);
        const uint64_t xOffset = (static_cast<uint64_t>(b) * seqLen_ + t) * dx_;
        const uint64_t pOffset = (static_cast<uint64_t>(b) * seqLen_ + t) * dx_ * dx_;
        StoreRow(xOutGm_, xOffset, outXUb, dx_);
        StoreRow(pOutGm_, pOffset, outPUb, dx_ * dx_);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void PredictState(Scratch& scratch)
    {
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> fUb = fBuf_.Get<float>();
        LocalTensor<float> bMatUb = bMatBuf_.Get<float>();
        LocalTensor<float> uUb = uBuf_.Get<float>();
        float* xPred = scratch.xPred;
        // 1. Predict Step
        // x_pred = F * x + B * u
        for (uint32_t i = 0U; i < dx_; ++i) {
            float sum = 0.0f;
            for (uint32_t j = 0U; j < dx_; ++j) {
                sum += fUb.GetValue(i * dx_ + j) * xUb.GetValue(j);
            }
            if (du_ > 0) {
                for (uint32_t k = 0U; k < du_; ++k) {
                    sum += bMatUb.GetValue(i * du_ + k) * uUb.GetValue(k);
                }
            }
            xPred[i] = sum;
        }

    }

    __aicore__ inline void PredictCovariance(Scratch& scratch)
    {
        LocalTensor<float> pUb = pBuf_.Get<float>();
        LocalTensor<float> fUb = fBuf_.Get<float>();
        LocalTensor<float> qUb = qBuf_.Get<float>();
        float* pPred = scratch.pPred;
        float* mMat = scratch.mMat;
        // P_pred = F * P * F^T + Q
        // First M = F * P
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t k = 0U; k < dx_; ++k) {
                float sum = 0.0f;
                for (uint32_t j = 0U; j < dx_; ++j) {
                    sum += fUb.GetValue(i * dx_ + j) * pUb.GetValue(j * dx_ + k);
                }
                mMat[i * dx_ + k] = sum;
            }
        }
        // Then P_pred = M * F^T + Q
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t l = 0U; l < dx_; ++l) {
                float sum = qUb.GetValue(i * dx_ + l);
                for (uint32_t k = 0U; k < dx_; ++k) {
                    sum += mMat[i * dx_ + k] * fUb.GetValue(l * dx_ + k);
                }
                pPred[i * dx_ + l] = sum;
            }
        }

    }

    __aicore__ inline void Innovation(Scratch& scratch)
    {
        LocalTensor<float> hUb = hBuf_.Get<float>();
        LocalTensor<float> zUb = zBuf_.Get<float>();
        float* xPred = scratch.xPred;
        float* yInnov = scratch.yInnov;
        // 2. Innovation Step
        // y_innov = z - H * x_pred
        for (uint32_t m = 0U; m < dz_; ++m) {
            float sum = zUb.GetValue(m);
            for (uint32_t j = 0U; j < dx_; ++j) {
                sum -= hUb.GetValue(m * dx_ + j) * xPred[j];
            }
            yInnov[m] = sum;
        }

    }

    __aicore__ inline void CrossCovariance(Scratch& scratch)
    {
        LocalTensor<float> hUb = hBuf_.Get<float>();
        float* pPred = scratch.pPred;
        float* pht = scratch.pht;
        // PHT = P_pred * H^T  (shape: dx_ x dz_)
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t m = 0U; m < dz_; ++m) {
                float sum = 0.0f;
                for (uint32_t j = 0U; j < dx_; ++j) {
                    sum += pPred[i * dx_ + j] * hUb.GetValue(m * dx_ + j);
                }
                pht[i * dz_ + m] = sum;
            }
        }

    }

    __aicore__ inline void InnovationCovariance(Scratch& scratch)
    {
        LocalTensor<float> hUb = hBuf_.Get<float>();
        LocalTensor<float> rUb = rBuf_.Get<float>();
        float* sMat = scratch.sMat;
        float* pht = scratch.pht;
        // S = H * P_pred * H^T + R = H * PHT + R  (shape: dz_ x dz_)
        for (uint32_t m = 0U; m < dz_; ++m) {
            for (uint32_t n = 0U; n < dz_; ++n) {
                float sum = rUb.GetValue(m * dz_ + n);
                for (uint32_t k = 0U; k < dx_; ++k) {
                    sum += hUb.GetValue(m * dx_ + k) * pht[k * dz_ + n];
                }
                sMat[m * dz_ + n] = sum;
            }
        }

    }

    __aicore__ inline void InvertInnovation(Scratch& scratch)
    {
        float* sMat = scratch.sMat;
        float* sInv = scratch.sInv;
        // Solve using S + epsilon*I. Inputs must have valid covariance matrices.
        constexpr float kEpsDamp = 1e-6f;
        if (dz_ == 1U) {
            sInv[0] = 1.0f / (sMat[0] + kEpsDamp);
        } else {
            const float s00 = sMat[0] + kEpsDamp;
            const float s01 = sMat[1];
            const float s10 = sMat[2];
            const float s11 = sMat[3] + kEpsDamp;
            // Normalize first: an absolute determinant floor changes the
            // gain for valid small-scale covariance matrices.
            const float scale = (s00 > s11) ? s00 : s11;
            const float a = s00 / scale;
            const float b = s01 / scale;
            const float c = s10 / scale;
            const float d = s11 / scale;
            const float invScaledDet = 1.0f / ((a * d - b * c) * scale);
            sInv[0] = d * invScaledDet;
            sInv[1] = -b * invScaledDet;
            sInv[2] = -c * invScaledDet;
            sInv[3] = a * invScaledDet;
        }

    }

    __aicore__ inline void Gain(Scratch& scratch)
    {
        float* sInv = scratch.sInv;
        float* pht = scratch.pht;
        float* kGain = scratch.kGain;
        // 3. Kalman Gain
        // K = PHT * S_inv  (shape: dx_ x dz_)
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t n = 0U; n < dz_; ++n) {
                float sum = 0.0f;
                for (uint32_t m = 0U; m < dz_; ++m) {
                    sum += pht[i * dz_ + m] * sInv[m * dz_ + n];
                }
                kGain[i * dz_ + n] = sum;
            }
        }

    }

    __aicore__ inline void UpdateState(Scratch& scratch)
    {
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> outXUb = outXBuf_.Get<float>();
        float* xPred = scratch.xPred;
        float* yInnov = scratch.yInnov;
        float* kGain = scratch.kGain;
        // 4. Update Step
        // x = x_pred + K * y_innov
        for (uint32_t i = 0U; i < dx_; ++i) {
            float sum = xPred[i];
            for (uint32_t n = 0U; n < dz_; ++n) {
                sum += kGain[i * dz_ + n] * yInnov[n];
            }
            xUb.SetValue(i, sum);
            outXUb.SetValue(i, sum);
        }

    }

    __aicore__ inline void UpdateCovariance(Scratch& scratch)
    {
        LocalTensor<float> pUb = pBuf_.Get<float>();
        LocalTensor<float> hUb = hBuf_.Get<float>();
        LocalTensor<float> rUb = rBuf_.Get<float>();
        LocalTensor<float> outPUb = outPBuf_.Get<float>();
        float* pPred = scratch.pPred;
        float* mMat = scratch.mMat;
        float* apMat = scratch.apMat;
        float* kGain = scratch.kGain;
        constexpr float kEpsDamp = 1e-6f;
        // Joseph form reduces cancellation and preserves the covariance
        // interpretation for the regularized observation noise R+eps*I.
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t j = 0U; j < dx_; ++j) {
                float value = (i == j) ? 1.0f : 0.0f;
                for (uint32_t n = 0U; n < dz_; ++n) {
                    value -= kGain[i * dz_ + n] * hUb.GetValue(n * dx_ + j);
                }
                mMat[i * dx_ + j] = value;
            }
        }
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t j = 0U; j < dx_; ++j) {
                float value = 0.0f;
                for (uint32_t k = 0U; k < dx_; ++k) {
                    value += mMat[i * dx_ + k] * pPred[k * dx_ + j];
                }
                apMat[i * dx_ + j] = value;
            }
        }
        for (uint32_t i = 0U; i < dx_; ++i) {
            for (uint32_t j = 0U; j < dx_; ++j) {
                float sum = 0.0f;
                for (uint32_t k = 0U; k < dx_; ++k) {
                    sum += apMat[i * dx_ + k] * mMat[j * dx_ + k];
                }
                for (uint32_t n = 0U; n < dz_; ++n) {
                    for (uint32_t m = 0U; m < dz_; ++m) {
                        const float r = rUb.GetValue(n * dz_ + m) + ((n == m) ? kEpsDamp : 0.0f);
                        sum += kGain[i * dz_ + n] * r * kGain[j * dz_ + m];
                    }
                }
                pUb.SetValue(i * dx_ + j, sum);
                outPUb.SetValue(i * dx_ + j, sum);
            }
        }

    }


private:
    __aicore__ inline void LoadRow(
        const LocalTensor<float>& destination,
        const GlobalTensor<float>& source, uint64_t offset, uint32_t elements)
    {
        DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0F};
        DataCopyPad(destination, source[offset], params, pad);
    }

    __aicore__ inline void StoreRow(
        const GlobalTensor<float>& destination, uint64_t offset,
        const LocalTensor<float>& source, uint32_t elements)
    {
        DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(destination[offset], source, params);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_, pBuf_, fBuf_, bMatBuf_, hBuf_, qBuf_, rBuf_;
    TBuf<TPosition::VECCALC> zBuf_, uBuf_, outXBuf_, outPBuf_;

    GlobalTensor<float> zGm_, uGm_, x0Gm_, p0Gm_, fGm_, bMatGm_, hGm_, qGm_, rGm_;
    GlobalTensor<float> xOutGm_, pOutGm_;

    uint32_t batchSize_ = 0U, seqLen_ = 0U, dx_ = 0U, dz_ = 0U, du_ = 0U;
};
}

#ifndef BATCHED_KALMAN_FILTER_ROLLOUT_OPP
extern "C" __global__ __aicore__ void batched_kalman_filter_rollout_kernel(
    GM_ADDR z, GM_ADDR u, GM_ADDR x0, GM_ADDR P0,
    GM_ADDR FMat, GM_ADDR BMat, GM_ADDR HMat, GM_ADDR QMat, GM_ADDR RMat,
    GM_ADDR xOut, GM_ADDR POut,
    BatchedKalmanFilterRolloutTiling tiling)
{
    BatchedKalmanFilterRolloutKernel kernel;
    kernel.Init(z, u, x0, P0, FMat, BMat, HMat, QMat, RMat, xOut, POut, tiling);
    kernel.Process();
}
#endif
