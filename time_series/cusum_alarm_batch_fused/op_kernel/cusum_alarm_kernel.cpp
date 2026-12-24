/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/** Batched two-sided CUSUM: per-batch sequential scan with optional alarm reset. */
#include "kernel_operator.h"
#ifndef CUSUM_ALARM_OPP
#include "../op_host/cusum_alarm_tiling.h"
#endif

using namespace AscendC;

namespace {
constexpr uint32_t kChunkSize = 1024U;

class CusumAlarmKernel {
public:
    __aicore__ inline CusumAlarmKernel() = default;

    template <typename Tiling>
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mu, GM_ADDR driftK, GM_ADDR thresholdH,
        GM_ADDR sPos, GM_ADDR sNeg, GM_ADDR alarms,
        const Tiling& tiling)
    {
        batchSize_ = tiling.batch_size;
        seqLen_ = tiling.seq_len;
        resetOnAlarm_ = (tiling.reset_on_alarm != 0U);

        uint64_t totalElements = static_cast<uint64_t>(batchSize_) * seqLen_;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), totalElements);
        muGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mu), batchSize_);
        driftKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(driftK), batchSize_);
        thresholdHGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(thresholdH), batchSize_);

        sPosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sPos), totalElements);
        sNegGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sNeg), totalElements);
        alarmsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alarms), totalElements);

        pipe_.InitBuffer(xBuf_, kChunkSize * sizeof(float));
        pipe_.InitBuffer(sPosBuf_, kChunkSize * sizeof(float));
        pipe_.InitBuffer(sNegBuf_, kChunkSize * sizeof(float));
        pipe_.InitBuffer(alarmBuf_, kChunkSize * sizeof(float));
        pipe_.InitBuffer(paramBuf_, 32U * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t block = GetBlockIdx();
        const uint32_t blocks = GetBlockNum();
        for (uint32_t b = block; b < batchSize_; b += blocks) {
            ProcessBatch(b);
        }
    }

private:
    struct State {
        float mu, drift, threshold, pos, neg;
    };

    __aicore__ inline float LoadParameter(const GlobalTensor<float>& source, uint32_t batch)
    {
        LocalTensor<float> param = paramBuf_.Get<float>();
        LoadRow(param, source, batch, 1U);
        pipe_barrier(PIPE_ALL);
        return param.GetValue(0);
    }

    __aicore__ inline void ProcessBatch(uint32_t batch)
    {
        State state{LoadParameter(muGm_, batch), LoadParameter(driftKGm_, batch),
                    LoadParameter(thresholdHGm_, batch), 0.0f, 0.0f};
        for (uint32_t offset = 0U; offset < seqLen_; offset += kChunkSize) {
            const uint32_t count = (offset + kChunkSize <= seqLen_) ? kChunkSize : (seqLen_ - offset);
            const uint64_t gmOffset = static_cast<uint64_t>(batch) * seqLen_ + offset;
            ProcessChunk(gmOffset, count, state);
        }
    }

    __aicore__ inline void ProcessChunk(uint64_t gmOffset, uint32_t count, State& state)
    {
        LocalTensor<float> x = xBuf_.Get<float>();
        LocalTensor<float> pos = sPosBuf_.Get<float>();
        LocalTensor<float> neg = sNegBuf_.Get<float>();
        LocalTensor<float> alarm = alarmBuf_.Get<float>();
        LoadRow(x, xGm_, gmOffset, count);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0U; i < count; ++i) {
            const float diff = x.GetValue(i) - state.mu;
            const float nextPos = state.pos + diff - state.drift;
            const float nextNeg = state.neg - diff - state.drift;
            state.pos = nextPos > 0.0f ? nextPos : 0.0f;
            state.neg = nextNeg > 0.0f ? nextNeg : 0.0f;
            const float triggered = (state.pos > state.threshold || state.neg > state.threshold) ? 1.0f : 0.0f;
            pos.SetValue(i, state.pos);
            neg.SetValue(i, state.neg);
            alarm.SetValue(i, triggered);
            if (resetOnAlarm_ && triggered > 0.5f) {
                state.pos = 0.0f;
                state.neg = 0.0f;
            }
        }
        pipe_barrier(PIPE_ALL);
        StoreRow(sPosGm_, gmOffset, pos, count);
        StoreRow(sNegGm_, gmOffset, neg, count);
        StoreRow(alarmsGm_, gmOffset, alarm, count);
        pipe_barrier(PIPE_ALL);
    }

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
    TBuf<TPosition::VECCALC> xBuf_, sPosBuf_, sNegBuf_, alarmBuf_, paramBuf_;
    GlobalTensor<float> xGm_, muGm_, driftKGm_, thresholdHGm_, sPosGm_, sNegGm_, alarmsGm_;

    uint32_t batchSize_ = 0U, seqLen_ = 0U;
    bool resetOnAlarm_ = false;
};
}

#ifndef CUSUM_ALARM_OPP
extern "C" __global__ __aicore__ void cusum_alarm_kernel(
    GM_ADDR x, GM_ADDR mu, GM_ADDR driftK, GM_ADDR thresholdH,
    GM_ADDR sPos, GM_ADDR sNeg, GM_ADDR alarms,
    CusumAlarmTiling tiling)
{
    CusumAlarmKernel kernel;
    kernel.Init(x, mu, driftK, thresholdH, sPos, sNeg, alarms, tiling);
    kernel.Process();
}
#endif
