/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/scan_kernel_utils.h"

using namespace AscendC;

namespace {

// coRNN (coupled oscillatory RNN, Rusch & Mishra, ICLR'21) fused sequence scan, fp32.
//
// Fuses the launch-bound per-timestep coRNN IMEX recurrence into a single kernel
// launch. Per batch b and timestep s (states y,z in R^H, input x_s in R^IN):
//
//   pre   = Wy y + Wz z + V x_s + b                (len H)
//   z_new = z + dt*( tanh(pre) - gamma*y - eps*z )
//   y_new = y + dt*z_new
//   out[b, s, :] = y_new
//
// Two coupled states (y position, z velocity) coupled through tanh every step, so
// there is no parallel/chunked form. Batches are independent: each AI core owns a
// contiguous slab of batches and runs its whole time loop locally, holding y,z in
// UB -- no SyncAll, no GM state round-trip, no workspace.
//
// `weight` is the transposed, column-packed projection [2H+IN, H]:
//   weight[0:H,     :] = Wy.T   (on y)
//   weight[H:2H,    :] = Wz.T   (on z)
//   weight[2H:2H+IN,:] = V.T    (on x_s)
// so the projection is an axpy accumulation over the 2H+IN contraction axis,
// matching the transposed-weight convention of the GRU / TiRex / LEM / CfC kernels.
// `bias` is [H]. dt, gamma, eps are baked constants (match the framework baseline).

constexpr float DT = 0.042f;
constexpr float GAMMA = 1.0f;
constexpr float EPS = 1.0f;

struct CornnScanFusedTiling {
  uint32_t batch;    // B
  uint32_t length;   // L
  uint32_t in_size;  // IN
  uint32_t hidden;   // H
};

class CornnScanFusedKernel {
 public:
  __aicore__ inline CornnScanFusedKernel() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                              GM_ADDR output, const CornnScanFusedTiling* t) {
    B_ = t->batch;
    L_ = t->length;
    IN_ = t->in_size;
    H_ = t->hidden;
    din_ = 2U * H_ + IN_;

    tensors_.input.SetGlobalBuffer((__gm__ float*)x, (uint64_t)B_ * L_ * IN_);
    tensors_.weight.SetGlobalBuffer((__gm__ float*)weight, (uint64_t)din_ * H_);
    tensors_.bias.SetGlobalBuffer((__gm__ float*)bias, H_);
    tensors_.output.SetGlobalBuffer((__gm__ float*)output, (uint64_t)B_ * L_ * H_);

    const uint32_t ldMax = (din_ > H_) ? din_ : H_;
    queues_.Init(pipe_, ldMax, H_);

    pipe_.InitBuffer(wBuf_, (uint64_t)din_ * H_ * sizeof(float));
    pipe_.InitBuffer(biasBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(preBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(wtmpBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(sgTmpBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(zcatBuf_, din_ * sizeof(float));
    state_.Init(pipe_, IN_, H_);
  }

  __aicore__ inline void Process() {
    const uint32_t blocks = GetBlockNum();
    const auto range = timeseries_kernel::SplitGroups(B_, blocks == 0U ? 1U : blocks, GetBlockIdx());

    // Persistent UB residents: full weight [din,H] and bias[H].
    LocalTensor<float> wfull = wBuf_.Get<float>();
    timeseries_kernel::LoadWeightRows(queues_.load, wfull, tensors_.weight, din_, H_);
    LocalTensor<float> bb = biasBuf_.Get<float>();
    timeseries_kernel::LoadAligned(queues_.load, bb, tensors_.bias, H_);

    for (uint32_t i = 0; i < range.count; ++i) {
      ProcessBatch(range.start + i, wfull, bb);
    }
  }

 private:
  __aicore__ inline void ProcessBatch(uint32_t b,
                                      const LocalTensor<float>& wfull,
                                      const LocalTensor<float>& bb) {
    LocalTensor<float> y = state_.position.Get<float>();
    LocalTensor<float> vel = state_.velocity.Get<float>();
    Duplicate(y, 0.0f, H_);
    Duplicate(vel, 0.0f, H_);

    LocalTensor<float> zcat = zcatBuf_.Get<float>();
    LocalTensor<float> ub = state_.input.Get<float>();
    LocalTensor<float> pre = preBuf_.Get<float>();
    LocalTensor<float> wtmp = wtmpBuf_.Get<float>();
    LocalTensor<float> sg = sgTmpBuf_.Get<float>();
    LocalTensor<float> t = state_.activation.Get<float>();
    LocalTensor<float> acc = state_.acceleration.Get<float>();
    LocalTensor<float> wk = state_.scratch.Get<float>();

    for (uint32_t s = 0; s < L_; ++s) {
      // load x_s [IN] (length need not be 32B-aligned -> DataCopyPad)
      timeseries_kernel::LoadPadded(queues_.load, ub, tensors_.input[((uint64_t)b * L_ + s) * IN_], IN_);

      // zcat = concat(y, z, x_s); pre = zcat @ W + b
      Adds(zcat[0], y, 0.0f, H_);
      Adds(zcat[H_], vel, 0.0f, H_);
      Adds(zcat[2U * H_], ub, 0.0f, IN_);
      timeseries_kernel::Project(pre, zcat, wfull, wtmp, din_, H_, H_);
      Add(pre, pre, bb, H_);

      timeseries_kernel::Tanh(t, pre, sg, H_);             // t = tanh(pre)

      // acc = tanh(pre) - gamma*y - eps*z
      Muls(acc, y, -GAMMA, H_);         // acc = -gamma*y
      Add(acc, acc, t, H_);             // acc = t - gamma*y
      Muls(wk, vel, -EPS, H_);          // wk  = -eps*z
      Add(acc, acc, wk, H_);            // acc = t - gamma*y - eps*z

      // z = z + dt*acc
      Muls(acc, acc, DT, H_);
      Add(vel, vel, acc, H_);

      // y = y + dt*z
      Muls(wk, vel, DT, H_);
      Add(y, y, wk, H_);

      // store out[b, s, :] = y
      timeseries_kernel::StorePadded(queues_.store, tensors_.output[((uint64_t)b * L_ + s) * H_], y, H_);
    }
  }

  TPipe pipe_;
  timeseries_kernel::ScanQueues queues_;
  TBuf<TPosition::VECCALC> wBuf_;
  TBuf<TPosition::VECCALC> biasBuf_;
  TBuf<TPosition::VECCALC> preBuf_;
  TBuf<TPosition::VECCALC> wtmpBuf_;
  TBuf<TPosition::VECCALC> sgTmpBuf_;
  TBuf<TPosition::VECCALC> zcatBuf_;
  timeseries_kernel::OscillatorStateBuffers state_;
  timeseries_kernel::ScanTensors tensors_;
  uint32_t B_ = 0;
  uint32_t L_ = 0;
  uint32_t IN_ = 0;
  uint32_t H_ = 0;
  uint32_t din_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void cornn_scan_fused(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tilingData, tiling);
  CornnScanFusedKernel op;
  op.Init(x, weight, bias, output,
          reinterpret_cast<const CornnScanFusedTiling*>(&tilingData));
  op.Process();
}
