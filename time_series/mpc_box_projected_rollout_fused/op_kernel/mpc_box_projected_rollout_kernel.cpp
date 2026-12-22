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
#include "mpc_box_projected_rollout_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMaxH = 32U;
constexpr uint32_t kMaxNx = 8U;
constexpr uint32_t kMaxNu = 4U;

class MpcBoxProjectedRolloutKernel {
public:
    __aicore__ inline MpcBoxProjectedRolloutKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR x0, GM_ADDR uInit, GM_ADDR A, GM_ADDR BMat, GM_ADDR xRef,
        GM_ADDR qDiag, GM_ADDR rDiag, GM_ADDR uMin, GM_ADDR uMax,
        GM_ADDR uOpt, GM_ADDR u0Cmd,
        const MpcBoxProjectedRolloutTiling& tiling)
    {
        batch_ = tiling.batch;
        horizon_ = tiling.horizon;
        nx_ = tiling.nx;
        nu_ = tiling.nu;
        numIters_ = tiling.num_iters;
        stepSize_ = tiling.step_size;

        x0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x0), static_cast<uint64_t>(batch_) * nx_);
        uInitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uInit), static_cast<uint64_t>(batch_) * horizon_ * nu_);
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(A), static_cast<uint64_t>(batch_) * nx_ * nx_);
        bMatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(BMat), static_cast<uint64_t>(batch_) * nx_ * nu_);
        xRefGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xRef), static_cast<uint64_t>(batch_) * horizon_ * nx_);
        qDiagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qDiag), static_cast<uint64_t>(nx_));
        rDiagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rDiag), static_cast<uint64_t>(nu_));
        uMinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uMin), static_cast<uint64_t>(nu_));
        uMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uMax), static_cast<uint64_t>(nu_));
        uOptGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uOpt), static_cast<uint64_t>(batch_) * horizon_ * nu_);
        u0CmdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u0Cmd), static_cast<uint64_t>(batch_) * nu_);

        pipe_.InitBuffer(xTrajBuffer_, (kMaxH + 1U) * kMaxNx * sizeof(float));
        pipe_.InitBuffer(uTrajBuffer_, kMaxH * kMaxNu * sizeof(float));
        pipe_.InitBuffer(gradUBuffer_, kMaxH * kMaxNu * sizeof(float));
        pipe_.InitBuffer(lambdaBuffer_, (kMaxH + 1U) * kMaxNx * sizeof(float));
        pipe_.InitBuffer(aMatBuffer_, kMaxNx * kMaxNx * sizeof(float));
        pipe_.InitBuffer(bMatBuffer_, kMaxNx * kMaxNu * sizeof(float));
        pipe_.InitBuffer(xRefBuffer_, kMaxH * kMaxNx * sizeof(float));
        pipe_.InitBuffer(qDiagBuffer_, 32U * sizeof(float));
        pipe_.InitBuffer(rDiagBuffer_, 32U * sizeof(float));
        pipe_.InitBuffer(uMinBuffer_, 32U * sizeof(float));
        pipe_.InitBuffer(uMaxBuffer_, 32U * sizeof(float));
        pipe_.InitBuffer(x0Buffer_, 32U * sizeof(float));
        pipe_.InitBuffer(u0Buffer_, 32U * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> qDiag = qDiagBuffer_.Get<float>();
        LocalTensor<float> rDiag = rDiagBuffer_.Get<float>();
        LocalTensor<float> uMin = uMinBuffer_.Get<float>();
        LocalTensor<float> uMax = uMaxBuffer_.Get<float>();
        LoadRow(qDiag, qDiagGm_, 0U, nx_);
        LoadRow(rDiag, rDiagGm_, 0U, nu_);
        LoadRow(uMin, uMinGm_, 0U, nu_);
        LoadRow(uMax, uMaxGm_, 0U, nu_);
        pipe_barrier(PIPE_ALL);
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t index = block; index < batch_; index += blocks) {
            ProcessBatch(index);
        }
    }

    __aicore__ inline void ProcessBatch(uint32_t b)
    {
        LocalTensor<float> xTraj = xTrajBuffer_.Get<float>();
        LocalTensor<float> uTraj = uTrajBuffer_.Get<float>();
        LocalTensor<float> aMat = aMatBuffer_.Get<float>();
        LocalTensor<float> bMat = bMatBuffer_.Get<float>();
        LocalTensor<float> xRef = xRefBuffer_.Get<float>();
        LocalTensor<float> x0 = x0Buffer_.Get<float>();
        LocalTensor<float> u0Buf = u0Buffer_.Get<float>();
        LoadRow(x0, x0Gm_, static_cast<uint64_t>(b) * nx_, nx_);
        LoadRow(uTraj, uInitGm_, static_cast<uint64_t>(b) * horizon_ * nu_, horizon_ * nu_);
        LoadRow(aMat, aGm_, static_cast<uint64_t>(b) * nx_ * nx_, nx_ * nx_);
        LoadRow(bMat, bMatGm_, static_cast<uint64_t>(b) * nx_ * nu_, nx_ * nu_);
        LoadRow(xRef, xRefGm_, static_cast<uint64_t>(b) * horizon_ * nx_, horizon_ * nx_);
        pipe_barrier(PIPE_ALL);

        for (uint32_t i = 0U; i < nx_; ++i) {
            xTraj.SetValue(i, x0.GetValue(i));
        }

        for (uint32_t iter = 0U; iter < numIters_; ++iter) {
            Rollout();
            TerminalCostate();
            BackwardGradient();
            ProjectControls();
        }
        pipe_barrier(PIPE_ALL);
        StoreRow(uOptGm_, static_cast<uint64_t>(b) * horizon_ * nu_, uTraj, horizon_ * nu_);
        for (uint32_t l = 0U; l < nu_; ++l) {
            u0Buf.SetValue(l, uTraj.GetValue(l));
        }
        pipe_barrier(PIPE_ALL);
        StoreRow(u0CmdGm_, static_cast<uint64_t>(b) * nu_, u0Buf, nu_);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void Rollout()
    {
        LocalTensor<float> xTraj = xTrajBuffer_.Get<float>();
        LocalTensor<float> uTraj = uTrajBuffer_.Get<float>();
        LocalTensor<float> aMat = aMatBuffer_.Get<float>();
        LocalTensor<float> bMat = bMatBuffer_.Get<float>();
        // 1. Forward rollout
        for (uint32_t t = 0U; t < horizon_; ++t) {
            for (uint32_t i = 0U; i < nx_; ++i) {
                float nextX = 0.0f;
                for (uint32_t j = 0U; j < nx_; ++j) {
                    nextX += aMat.GetValue(i * nx_ + j) * xTraj.GetValue(t * nx_ + j);
                }
                for (uint32_t l = 0U; l < nu_; ++l) {
                    nextX += bMat.GetValue(i * nu_ + l) * uTraj.GetValue(t * nu_ + l);
                }
                xTraj.SetValue((t + 1U) * nx_ + i, nextX);
            }
        }


    }

    __aicore__ inline void TerminalCostate()
    {
        LocalTensor<float> xTraj = xTrajBuffer_.Get<float>();
        LocalTensor<float> lambda = lambdaBuffer_.Get<float>();
        LocalTensor<float> xRef = xRefBuffer_.Get<float>();
        LocalTensor<float> qDiag = qDiagBuffer_.Get<float>();
        // 2. Terminal costate lambda_H
        for (uint32_t i = 0U; i < nx_; ++i) {
            float diff = xTraj.GetValue(horizon_ * nx_ + i) - xRef.GetValue((horizon_ - 1U) * nx_ + i);
            lambda.SetValue(horizon_ * nx_ + i, qDiag.GetValue(i) * diff);
        }


    }

    __aicore__ inline void BackwardGradient()
    {
        LocalTensor<float> xTraj = xTrajBuffer_.Get<float>();
        LocalTensor<float> uTraj = uTrajBuffer_.Get<float>();
        LocalTensor<float> gradU = gradUBuffer_.Get<float>();
        LocalTensor<float> lambda = lambdaBuffer_.Get<float>();
        LocalTensor<float> aMat = aMatBuffer_.Get<float>();
        LocalTensor<float> bMat = bMatBuffer_.Get<float>();
        LocalTensor<float> xRef = xRefBuffer_.Get<float>();
        LocalTensor<float> qDiag = qDiagBuffer_.Get<float>();
        LocalTensor<float> rDiag = rDiagBuffer_.Get<float>();
        // 3. Backward adjoint costate & control gradient
        for (int32_t t = static_cast<int32_t>(horizon_) - 1; t >= 0; --t) {
            const uint32_t ut = static_cast<uint32_t>(t);
            for (uint32_t l = 0U; l < nu_; ++l) {
                float grad = rDiag.GetValue(l) * uTraj.GetValue(ut * nu_ + l);
                for (uint32_t i = 0U; i < nx_; ++i) {
                    grad += bMat.GetValue(i * nu_ + l) * lambda.GetValue((ut + 1U) * nx_ + i);
                }
                gradU.SetValue(ut * nu_ + l, grad);
            }
            for (uint32_t j = 0U; j < nx_; ++j) {
                float diff = xTraj.GetValue(ut * nx_ + j) - xRef.GetValue(ut * nx_ + j);
                float lam = qDiag.GetValue(j) * diff;
                for (uint32_t i = 0U; i < nx_; ++i) {
                    lam += aMat.GetValue(i * nx_ + j) * lambda.GetValue((ut + 1U) * nx_ + i);
                }
                lambda.SetValue(ut * nx_ + j, lam);
            }
        }


    }

    __aicore__ inline void ProjectControls()
    {
        LocalTensor<float> uTraj = uTrajBuffer_.Get<float>();
        LocalTensor<float> gradU = gradUBuffer_.Get<float>();
        LocalTensor<float> uMin = uMinBuffer_.Get<float>();
        LocalTensor<float> uMax = uMaxBuffer_.Get<float>();
        // 4. Projected Gradient Step & Box Clipping
        for (uint32_t t = 0U; t < horizon_; ++t) {
            for (uint32_t l = 0U; l < nu_; ++l) {
                float uVal = uTraj.GetValue(t * nu_ + l) - stepSize_ * gradU.GetValue(t * nu_ + l);
                const float uMinVal = uMin.GetValue(l);
                const float uMaxVal = uMax.GetValue(l);
                if (uVal < uMinVal) uVal = uMinVal;
                if (uVal > uMaxVal) uVal = uMaxVal;
                uTraj.SetValue(t * nu_ + l, uVal);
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
    TBuf<TPosition::VECCALC> xTrajBuffer_, uTrajBuffer_, gradUBuffer_, lambdaBuffer_;
    TBuf<TPosition::VECCALC> aMatBuffer_, bMatBuffer_, xRefBuffer_;
    TBuf<TPosition::VECCALC> qDiagBuffer_, rDiagBuffer_, uMinBuffer_, uMaxBuffer_;
    TBuf<TPosition::VECCALC> x0Buffer_, u0Buffer_;

    GlobalTensor<float> x0Gm_, uInitGm_, aGm_, bMatGm_, xRefGm_;
    GlobalTensor<float> qDiagGm_, rDiagGm_, uMinGm_, uMaxGm_, uOptGm_, u0CmdGm_;

    uint32_t batch_ = 0U, horizon_ = 0U, nx_ = 0U, nu_ = 0U, numIters_ = 0U;
    float stepSize_ = 0.05f;
};
}

extern "C" __global__ __aicore__ void mpc_box_projected_rollout_kernel(
    GM_ADDR x0, GM_ADDR uInit, GM_ADDR A, GM_ADDR BMat, GM_ADDR xRef,
    GM_ADDR qDiag, GM_ADDR rDiag, GM_ADDR uMin, GM_ADDR uMax,
    GM_ADDR uOpt, GM_ADDR u0Cmd,
    MpcBoxProjectedRolloutTiling tiling)
{
    MpcBoxProjectedRolloutKernel kernel;
    kernel.Init(x0, uInit, A, BMat, xRef, qDiag, rDiag, uMin, uMax, uOpt, u0Cmd, tiling);
    kernel.Process();
}
