/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_ROLLOUT_KERNEL_H_
#define PID_ROLLOUT_KERNEL_H_

#include "pid_scalar_kernel.h"
#include "pid_rollout_tiling.h"

namespace pid_rollout {

using namespace AscendC;
using pid_scalar::AbsF;
using pid_scalar::BindGlobal;
using pid_scalar::DistributeTasks;
using pid_scalar::MaxF;
using pid_scalar::TaskRange;

constexpr uint32_t kResultCount = 8U;
constexpr float kLargeScore = 3.4028234663852886e30f;
constexpr uint32_t kMaxDelayBuffer = 32U;
// The 768-float SIMD lanes, scratch and 32 delay slots fit the 192 KB UB.
constexpr uint32_t kCalcNamedBlocks = 17U;
constexpr uint32_t kCalcTotalBlocks = kCalcNamedBlocks + kMaxDelayBuffer;
constexpr uint32_t kGainBlocks = 3U;
constexpr int32_t kQueueDepth = 1;

enum class PlantModel { Integrating, FirstOrder, SecondOrder };

struct PlantParameters {
    float a1;
    float a2;
    float b;
    float initial_y;
    float target;
    uint32_t delay_len;
};

struct StepConfig {
    uint32_t sim_steps;
    float dt;
    float inv_dt;
    float settle_band;
    float overshoot_weight;
    float settling_weight;
    float control_weight;
};

__aicore__ inline uint64_t PlaneStride(uint32_t batch, uint32_t candidates)
{
    return ((static_cast<uint64_t>(batch) * candidates + 7U) / 8U) * 8U;
}

__aicore__ inline DataCopyExtParams CopyBytes(uint32_t bytes)
{
    DataCopyExtParams params;
    params.blockCount = 1U;
    params.blockLen = bytes;
    params.srcStride = 0U;
    params.dstStride = 0U;
    params.rsv = 0U;
    return params;
}

class CandidateGains {
public:
    __aicore__ inline CandidateGains() {}

    __aicore__ inline void Init(GM_ADDR kp, GM_ADDR ki, GM_ADDR kd)
    {
        kp_gm = BindGlobal<float>(kp);
        ki_gm = BindGlobal<float>(ki);
        kd_gm = BindGlobal<float>(kd);
    }

    GlobalTensor<float> kp_gm;
    GlobalTensor<float> ki_gm;
    GlobalTensor<float> kd_gm;
};

template <PlantModel model>
class LocalRollout {
public:
    __aicore__ inline LocalRollout() {}

    __aicore__ inline void Init(GM_ADDR a1, GM_ADDR a2, GM_ADDR b, GM_ADDR delay, GM_ADDR y0, GM_ADDR sp,
                                GM_ADDR kp, GM_ADDR ki, GM_ADDR kd, GM_ADDR partial_result)
    {
        if constexpr (model != PlantModel::Integrating) {
            a1_gm = BindGlobal<float>(a1);
        }
        if constexpr (model == PlantModel::SecondOrder) {
            a2_gm = BindGlobal<float>(a2);
        }
        b_gm = BindGlobal<float>(b);
        delay_gm = BindGlobal<int32_t>(delay);
        y0_gm = BindGlobal<float>(y0);
        sp_gm = BindGlobal<float>(sp);
        gains_gm.Init(kp, ki, kd);
        partial_result_gm = BindGlobal<float>(partial_result);
    }

    __aicore__ inline void Process(const __gm__ LocalTilingData* tiling)
    {
        const uint32_t batch = tiling->batch;
        const uint32_t candidates = tiling->candidates;
        const uint32_t candidate_start = tiling->candidate_start;
        const uint32_t candidate_count = tiling->candidate_count;
        const uint32_t core_num = tiling->core_num;
        const uint32_t sim_steps = tiling->sim_steps;
        if (batch == 0U || candidates == 0U || sim_steps == 0U || candidate_count == 0U ||
            tiling->tile_count == 0U || core_num == 0U) {
            return;
        }
        const float dt = tiling->sample_interval;
        const StepConfig weights{sim_steps, dt,
                                 1.0f / MaxF(dt, pid_scalar::kEpsilon),
                                 tiling->settle_band, tiling->overshoot_weight, tiling->settling_weight,
                                 tiling->control_weight};

        TPipe pipe;
        InitBuffers(pipe);
        const TaskRange range = DistributeTasks(batch, core_num);
        const uint64_t plane_stride = PlaneStride(batch, candidates);
        for (uint32_t loop = range.begin; loop < range.end; ++loop) {
            const PlantParameters plant = ReadPlant(loop);
            for (uint32_t sub = 0U; sub < candidate_count; sub += kLane) {
                const uint32_t remaining = candidate_count - sub;
                const uint32_t cnt = remaining < kLane ? remaining : kLane;
                const uint32_t cand0 = candidate_start + sub;
                LocalTensor<float> gains = LoadGains(cand0, cnt);
                Simulate(plant, weights, gains, cnt);
                in_queue.FreeTensor(gains);
                StoreResults(weights, cnt, plane_stride, static_cast<uint64_t>(loop) * candidates + cand0);
            }
        }
    }

private:
    __aicore__ inline PlantParameters ReadPlant(uint32_t loop)
    {
        PlantParameters plant{};
        if constexpr (model != PlantModel::Integrating) {
            plant.a1 = a1_gm.GetValue(loop);
        }
        if constexpr (model == PlantModel::SecondOrder) {
            plant.a2 = a2_gm.GetValue(loop);
        }
        plant.b = b_gm.GetValue(loop);
        int32_t delay = delay_gm.GetValue(loop);
        if (delay < 0) {
            delay = 0;
        }
        if (delay >= static_cast<int32_t>(kMaxDelayBuffer)) {
            delay = static_cast<int32_t>(kMaxDelayBuffer - 1U);
        }
        plant.delay_len = static_cast<uint32_t>(delay);
        plant.initial_y = y0_gm.GetValue(loop);
        plant.target = sp_gm.GetValue(loop);
        return plant;
    }

    __aicore__ inline void InitBuffers(TPipe& pipe)
    {
        // Queues own GM/UB dependencies. Scratch stays on the V pipe.
        pipe.InitBuffer(in_queue, kQueueDepth, kGainBlocks * kLane * sizeof(float));
        pipe.InitBuffer(out_queue, kQueueDepth, kMetricPlanes * kLane * sizeof(float));
        pipe.InitBuffer(calc_buf, kCalcTotalBlocks * kLane * sizeof(float));
        LocalTensor<float> base = calc_buf.Get<float>();
        y = base[0U * kLane];
        integral = base[1U * kLane];
        prev_error = base[2U * kLane];
        iae = base[3U * kLane];
        ise = base[4U * kLane];
        maxos = base[5U * kLane];
        settling = base[6U * kLane];
        ce = base[7U * kLane];
        error = base[8U * kLane];
        deriv = base[9U * kLane];
        control = base[10U * kLane];
        y_prev = base[11U * kLane];  // second-order history state y[k-1]
        ae = base[12U * kLane];
        tmp = base[13U * kLane];
        ytmp = base[14U * kLane];
        dtmp = base[15U * kLane];
        tval = base[16U * kLane];
        ring = base[kCalcNamedBlocks * kLane];  // [kMaxDelayBuffer][kLane]
    }

    __aicore__ inline LocalTensor<float> LoadGains(uint32_t cand0, uint32_t cnt)
    {
        // Byte-exact DMA keeps the unaligned tail of the final candidate tile.
        const DataCopyExtParams gain_params = CopyBytes(cnt * sizeof(float));
        const DataCopyPadExtParams<float> gain_pad{false, 0U, 0U, 0.0f};
        // Copy-in this sub-tile of candidate gains (GM -> UB) through the in queue;
        // EnQue/DeQue makes the framework insert the MTE2->V dependency.
        LocalTensor<float> gains = in_queue.AllocTensor<float>();
        DataCopyPad(gains[0U * kLane], gains_gm.kp_gm[cand0], gain_params, gain_pad);
        DataCopyPad(gains[1U * kLane], gains_gm.ki_gm[cand0], gain_params, gain_pad);
        DataCopyPad(gains[2U * kLane], gains_gm.kd_gm[cand0], gain_params, gain_pad);
        in_queue.EnQue(gains);
        gains = in_queue.DeQue<float>();
        return gains;
    }

    __aicore__ inline void ResetState(float initial_y, float target, uint32_t cnt)
    {
        // Initialise rollout state vectors.
        Duplicate(y, initial_y, cnt);
        if constexpr (model == PlantModel::SecondOrder) {
            Duplicate(y_prev, initial_y, cnt);
        }
        Duplicate(integral, 0.0f, cnt);
        Duplicate(prev_error, target - initial_y, cnt);
        Duplicate(iae, 0.0f, cnt);
        Duplicate(ise, 0.0f, cnt);
        Duplicate(maxos, 0.0f, cnt);
        Duplicate(settling, 0.0f, cnt);
        Duplicate(ce, 0.0f, cnt);
        Duplicate(error, target - initial_y, cnt);
        Duplicate(ring, 0.0f, kMaxDelayBuffer * kLane);
    }

    __aicore__ inline void UpdateControl(LocalTensor<float>& kpv, LocalTensor<float>& kiv, LocalTensor<float>& kdv,
                                        float dt, float inv_dt, uint32_t cnt)
    {
        // `error` already holds e[k] = target - y[k]: initialised before the loop
        // and then carried from the previous step's response error computed below,
        // so the redundant top-of-loop (target - y) recompute is dropped.
        // integral += error * dt
        Muls(tmp, error, dt, cnt);
        Add(integral, integral, tmp, cnt);
        // derivative = (error - prev_error) * inv_dt
        Sub(deriv, error, prev_error, cnt);
        Muls(deriv, deriv, inv_dt, cnt);
        // prev_error = error  (save e[k] before `error` is advanced to e[k+1])
        Adds(prev_error, error, 0.0f, cnt);
        // control = kp*error + ki*integral + kd*deriv
        Mul(control, kpv, error, cnt);
        Mul(tmp, kiv, integral, cnt);
        Add(control, control, tmp, cnt);
        Mul(tmp, kdv, deriv, cnt);
        Add(control, control, tmp, cnt);
        // clamp(control, -10, 10)
        Maxs(control, control, -10.0f, cnt);
        Mins(control, control, 10.0f, cnt);
    }

    __aicore__ inline void UpdateOutput(const PlantParameters& plant, uint32_t& head, uint32_t cnt)
    {
        if (plant.delay_len == 0U) {
            Muls(dtmp, control, plant.b, cnt);
        } else {
            LocalTensor<float> slot = ring[head * kLane];
            Muls(dtmp, slot, plant.b, cnt);
            Adds(slot, control, 0.0f, cnt);
            ++head;
            if (head == plant.delay_len) {
                head = 0U;
            }
        }
        if constexpr (model == PlantModel::Integrating) {
            Add(y, y, dtmp, cnt);
        } else if constexpr (model == PlantModel::FirstOrder) {
            Muls(ytmp, y, plant.a1, cnt);
            Add(y, ytmp, dtmp, cnt);
        } else {
            // SOPDT 2nd order: y[k+1] = a1*y[k] + a2*y[k-1] + b*u[k-delay].
            // Summation order matches the CPU reference ((a1*y + a2*y_prev) + b*u)
            // so the long-horizon recurrence stays float-aligned with it.
            Muls(ytmp, y, plant.a1, cnt);       // a1 * y[k]
            Muls(tmp, y_prev, plant.a2, cnt);   // a2 * y[k-1]
            Add(ytmp, ytmp, tmp, cnt);          // a1*y[k] + a2*y[k-1]
            Add(ytmp, ytmp, dtmp, cnt);         // + b * delayed_control -> y[k+1]
            Adds(y_prev, y, 0.0f, cnt);         // shift history: y[k-1] <- y[k]
            Adds(y, ytmp, 0.0f, cnt);           // y[k] <- y[k+1]
        }
    }

    __aicore__ inline void AccumulateMetrics(float target, const StepConfig& weights, float time_value, uint32_t cnt)
    {
        const float dt = weights.dt;
        const float settle_band = weights.settle_band;
        // response error e[k+1] = target - y; reused as the next step's `error`.
        Muls(error, y, -1.0f, cnt);
        Adds(error, error, target, cnt);
        // abs_error
        Abs(ae, error, cnt);
        // iae += |e| * dt  (fused multiply-accumulate; metric sum, not in feedback)
        Axpy(iae, ae, dt, cnt);
        // ise += e*e * dt
        Mul(tmp, error, error, cnt);
        Axpy(ise, tmp, dt, cnt);
        // max_overshoot = max(max_overshoot, y - target)
        Adds(tmp, y, -target, cnt);
        Max(maxos, maxos, tmp, cnt);
        // control_energy += control*control * dt
        Mul(tmp, control, control, cnt);
        Axpy(ce, tmp, dt, cnt);
        // settling = (|e| > band) ? (time+dt) : settling, accumulated as
        // settling = max(settling, (ae>band) ? tval : 0) since tval increases monotonically.
        // q = min(relu(ae-band)*HUGE, tval): HUGE for ae>band -> tval, 0 otherwise.
        Duplicate(tval, time_value + dt, cnt);
        Adds(tmp, ae, -settle_band, cnt);   // p = ae - band
        Maxs(tmp, tmp, 0.0f, cnt);          // relu(p)
        Muls(tmp, tmp, 1.0e15f, cnt);       // saturate positive p to huge
        Min(tmp, tmp, tval, cnt);           // q = min(huge, tval)
        Max(settling, settling, tmp, cnt);  // settling = max(settling, q)
    }

    __aicore__ inline void Simulate(const PlantParameters& plant, const StepConfig& weights,
                                    LocalTensor<float>& gains, uint32_t cnt)
    {
        LocalTensor<float> kpv = gains[0U * kLane];
        LocalTensor<float> kiv = gains[1U * kLane];
        LocalTensor<float> kdv = gains[2U * kLane];
        ResetState(plant.initial_y, plant.target, cnt);

        uint32_t head = 0U;
        float time_value = 0.0f;
        for (uint32_t step = 0U; step < weights.sim_steps; ++step) {
            UpdateControl(kpv, kiv, kdv, weights.dt, weights.inv_dt, cnt);
            UpdateOutput(plant, head, cnt);
            AccumulateMetrics(plant.target, weights, time_value, cnt);
            time_value += weights.dt;
        }
    }

    __aicore__ inline void StoreResults(const StepConfig& weights, uint32_t cnt, uint64_t plane_stride, uint64_t off)
    {
        // overshoot = max(max_overshoot, 0)
        Maxs(maxos, maxos, 0.0f, cnt);

        // Assemble per-candidate score + metrics into the out-queue tensor.
        LocalTensor<float> result = out_queue.AllocTensor<float>();
        LocalTensor<float> out_score = result[0U * kLane];
        LocalTensor<float> out_iae = result[1U * kLane];
        LocalTensor<float> out_ise = result[2U * kLane];
        LocalTensor<float> out_maxos = result[3U * kLane];
        LocalTensor<float> out_settling = result[4U * kLane];

        // score = iae + ow*overshoot + sw*settling + cw*ce
        Muls(out_score, maxos, weights.overshoot_weight, cnt);
        Add(out_score, out_score, iae, cnt);
        Muls(tmp, settling, weights.settling_weight, cnt);
        Add(out_score, out_score, tmp, cnt);
        Muls(tmp, ce, weights.control_weight, cnt);
        Add(out_score, out_score, tmp, cnt);
        Adds(out_iae, iae, 0.0f, cnt);
        Adds(out_ise, ise, 0.0f, cnt);
        Adds(out_maxos, maxos, 0.0f, cnt);
        Adds(out_settling, settling, 0.0f, cnt);

        out_queue.EnQue(result);
        result = out_queue.DeQue<float>();

        // Publish per-candidate score + metrics to GM planes (UB -> GM).
        // Byte-exact DMA writes only the owned candidates, so a partial tail
        // tile is stored fully and adjacent cores never share a written block.
        const DataCopyExtParams store_params = CopyBytes(cnt * sizeof(float));
        DataCopyPad(partial_result_gm[0U * plane_stride + off], result[0U * kLane], store_params);
        DataCopyPad(partial_result_gm[1U * plane_stride + off], result[1U * kLane], store_params);
        DataCopyPad(partial_result_gm[2U * plane_stride + off], result[2U * kLane], store_params);
        DataCopyPad(partial_result_gm[3U * plane_stride + off], result[3U * kLane], store_params);
        DataCopyPad(partial_result_gm[4U * plane_stride + off], result[4U * kLane], store_params);
        out_queue.FreeTensor(result);
    }

    GlobalTensor<float> a1_gm;
    GlobalTensor<float> a2_gm;
    GlobalTensor<float> b_gm;
    GlobalTensor<int32_t> delay_gm;
    GlobalTensor<float> y0_gm;
    GlobalTensor<float> sp_gm;
    CandidateGains gains_gm;
    GlobalTensor<float> partial_result_gm;
    TQue<TPosition::VECIN, kQueueDepth> in_queue;
    TQue<TPosition::VECOUT, kQueueDepth> out_queue;
    TBuf<TPosition::VECCALC> calc_buf;
    LocalTensor<float> y;
    LocalTensor<float> integral;
    LocalTensor<float> prev_error;
    LocalTensor<float> iae;
    LocalTensor<float> ise;
    LocalTensor<float> maxos;
    LocalTensor<float> settling;
    LocalTensor<float> ce;
    LocalTensor<float> error;
    LocalTensor<float> deriv;
    LocalTensor<float> control;
    LocalTensor<float> y_prev;
    LocalTensor<float> ae;
    LocalTensor<float> tmp;
    LocalTensor<float> ytmp;
    LocalTensor<float> dtmp;
    LocalTensor<float> tval;
    LocalTensor<float> ring;
};

class FinalRollout {
public:
    __aicore__ inline FinalRollout() {}

    __aicore__ inline void Init(
        GM_ADDR kp, GM_ADDR ki, GM_ADDR kd, GM_ADDR metrics, GM_ADDR best_result, GM_ADDR best_idx)
    {
        gains_gm.Init(kp, ki, kd);
        metrics_gm = BindGlobal<float>(metrics);
        best_result_gm = BindGlobal<float>(best_result);
        best_idx_gm = BindGlobal<int32_t>(best_idx);
    }

    __aicore__ inline void Process(const __gm__ FinalTilingData* tiling)
    {
        const uint32_t batch = tiling->batch;
        const uint32_t candidates = tiling->candidates;
        const uint32_t core_num = tiling->core_num;
        if (batch == 0U || candidates == 0U || core_num == 0U) {
            return;
        }
        const TaskRange range = DistributeTasks(batch, core_num);
        if (range.begin >= range.end) {
            return;
        }
        const uint64_t plane_stride = PlaneStride(batch, candidates);

        // Each core writes a disjoint slice of best_result/best_idx. Scalar SetValue
        // to GM does a cached read-modify-write of the surrounding cache line, so two
        // cores whose outputs share a line race and lose updates. Stage every loop's
        // result in UB and publish it with a byte-exact DMA (DataCopyPad), which writes
        // only the owned bytes and is coherent across cores.
        TPipe pipe;
        TBuf<TPosition::VECCALC> res_buf;
        TBuf<TPosition::VECCALC> idx_buf;
        pipe.InitBuffer(res_buf, 32U);  // kResultCount floats (32 bytes)
        pipe.InitBuffer(idx_buf, 32U);  // one int32 (min UB block)
        LocalTensor<float> res_ub = res_buf.Get<float>();
        LocalTensor<int32_t> idx_ub = idx_buf.Get<int32_t>();

        const TEventID ev_s_mte3 = pipe.AllocEventID<HardEvent::S_MTE3>();
        const TEventID ev_mte3_s = pipe.AllocEventID<HardEvent::MTE3_S>();

        const DataCopyExtParams res_params = CopyBytes(kResultCount * sizeof(float));
        const DataCopyExtParams idx_params = CopyBytes(sizeof(int32_t));

        for (uint32_t loop = range.begin; loop < range.end; ++loop) {
            SelectBest(res_ub, idx_ub, static_cast<uint64_t>(loop) * candidates, candidates, plane_stride);

            SetFlag<HardEvent::S_MTE3>(ev_s_mte3);
            WaitFlag<HardEvent::S_MTE3>(ev_s_mte3);
            DataCopyPad(best_result_gm[static_cast<uint64_t>(loop) * kResultCount], res_ub, res_params);
            DataCopyPad(best_idx_gm[loop], idx_ub, idx_params);
            SetFlag<HardEvent::MTE3_S>(ev_mte3_s);
            WaitFlag<HardEvent::MTE3_S>(ev_mte3_s);
        }

        pipe.ReleaseEventID<HardEvent::S_MTE3>(ev_s_mte3);
        pipe.ReleaseEventID<HardEvent::MTE3_S>(ev_mte3_s);
    }

private:
    __aicore__ inline void SelectBest(LocalTensor<float>& res_ub, LocalTensor<int32_t>& idx_ub,
                                     uint64_t row, uint32_t candidates, uint64_t plane_stride)
    {
        float best_score = kLargeScore;
        int32_t best_candidate = 0;
        for (uint32_t c = 0U; c < candidates; ++c) {
            float sc = metrics_gm.GetValue(row + c);
            if (sc != sc || AbsF(sc) > 1.0e20f) {
                sc = kLargeScore;
            }
            if (sc < best_score) {
                best_score = sc;
                best_candidate = static_cast<int32_t>(c);
            }
        }

        const uint64_t bi = row + static_cast<uint64_t>(best_candidate);
        res_ub.SetValue(0U, best_score);
        res_ub.SetValue(1U, gains_gm.kp_gm.GetValue(static_cast<uint32_t>(best_candidate)));
        res_ub.SetValue(2U, gains_gm.ki_gm.GetValue(static_cast<uint32_t>(best_candidate)));
        res_ub.SetValue(3U, gains_gm.kd_gm.GetValue(static_cast<uint32_t>(best_candidate)));
        res_ub.SetValue(4U, metrics_gm.GetValue(1U * plane_stride + bi));
        res_ub.SetValue(5U, metrics_gm.GetValue(2U * plane_stride + bi));
        res_ub.SetValue(6U, metrics_gm.GetValue(3U * plane_stride + bi));
        res_ub.SetValue(7U, metrics_gm.GetValue(4U * plane_stride + bi));
        idx_ub.SetValue(0U, best_candidate);
    }

    CandidateGains gains_gm;
    GlobalTensor<float> metrics_gm;
    GlobalTensor<float> best_result_gm;
    GlobalTensor<int32_t> best_idx_gm;
};

template <PlantModel model>
__aicore__ inline void RunLocalRollout(
    GM_ADDR a1, GM_ADDR a2, GM_ADDR b, GM_ADDR delay, GM_ADDR y0, GM_ADDR sp, GM_ADDR kp, GM_ADDR ki, GM_ADDR kd,
    GM_ADDR partial_result, GM_ADDR tiling)
{
    // Only the AIV subcore can issue the vector instructions.
    if ASCEND_IS_AIC {
        return;
    }
    LocalRollout<model> rollout;
    rollout.Init(a1, a2, b, delay, y0, sp, kp, ki, kd, partial_result);
    rollout.Process(reinterpret_cast<const __gm__ LocalTilingData*>(tiling));
}

__aicore__ inline void RunFinalRollout(
    GM_ADDR kp, GM_ADDR ki, GM_ADDR kd, GM_ADDR metrics, GM_ADDR best_result, GM_ADDR best_idx, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        return;
    }
    FinalRollout rollout;
    rollout.Init(kp, ki, kd, metrics, best_result, best_idx);
    rollout.Process(reinterpret_cast<const __gm__ FinalTilingData*>(tiling));
}

}  // namespace pid_rollout

#endif  // PID_ROLLOUT_KERNEL_H_
