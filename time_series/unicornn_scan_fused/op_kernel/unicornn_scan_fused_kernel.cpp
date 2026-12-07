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

// UnICORNN (undamped independent controlled oscillatory RNN, Rusch & Mishra ICML'21)
// fused sequence scan, fp32.
//
// Fuses the launch-bound per-timestep UnICORNN recurrence into a single kernel
// launch. Per batch b, timestep s (states y,z in R^H, input x_s in R^IN):
//
//   arg   = w (.) y + V x_s + b           (w is DIAGONAL recurrent: elementwise)
//   sig_c = sigmoid(c)                     (per-neuron control step size, time-const)
//   z     = z - dt*sig_c*( tanh(arg) + alpha*y )
//   y     = y + dt*sig_c*z
//   out[b, s, :] = y
//
// Hidden-hidden coupling is diagonal (independent per channel); only the input
// projection V x_s is a matmul. Nonlinear tanh feedback -> no parallel/chunked form;
// NPU has no native UnICORNN primitive. Batches are independent: each AI core owns a
// contiguous slab of batches and runs its whole time loop locally, holding y,z in
// UB -- no SyncAll, no GM state round-trip, no workspace.
//
// `weight` is the column-packed transposed projection [IN+2, H]:
//   weight[0:IN, :] = V.T   (input projection, matmul over IN)
//   weight[IN,   :] = w     (diagonal recurrent weight, elementwise)
//   weight[IN+1, :] = c     (per-neuron control)
// `bias` is [H] = b. dt, alpha are baked constants (match the framework baseline).

constexpr float DT = 0.042f;
constexpr float ALPHA = 1.0f;

struct UnicornnScanFusedTiling {
  uint32_t batch;    // B
  uint32_t length;   // L
  uint32_t in_size;  // IN
  uint32_t hidden;   // H
};

class UnicornnScanFusedKernel {
 public:
  __aicore__ inline UnicornnScanFusedKernel() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                              GM_ADDR output, const UnicornnScanFusedTiling* t) {
    B_ = t->batch;
    L_ = t->length;
    IN_ = t->in_size;
    H_ = t->hidden;
    wrows_ = IN_ + 2U;

    tensors_.input.SetGlobalBuffer((__gm__ float*)x, (uint64_t)B_ * L_ * IN_);
    tensors_.weight.SetGlobalBuffer((__gm__ float*)weight, (uint64_t)wrows_ * H_);
    tensors_.bias.SetGlobalBuffer((__gm__ float*)bias, H_);
    tensors_.output.SetGlobalBuffer((__gm__ float*)output, (uint64_t)B_ * L_ * H_);

    const uint32_t ldMax = (IN_ > H_) ? IN_ : H_;
    queues_.Init(pipe_, ldMax, H_);

    pipe_.InitBuffer(wBuf_, (uint64_t)wrows_ * H_ * sizeof(float));
    pipe_.InitBuffer(biasBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(sigcBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(preBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(argBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(wtmpBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(sgTmpBuf_, H_ * sizeof(float));
    state_.Init(pipe_, IN_, H_);
  }

  __aicore__ inline void Process() {
    const uint32_t blocks = GetBlockNum();
    const auto range = timeseries_kernel::SplitGroups(B_, blocks == 0U ? 1U : blocks, GetBlockIdx());

    // Persistent UB residents: full weight [IN+2,H] and bias[H].
    LocalTensor<float> wfull = wBuf_.Get<float>();
    timeseries_kernel::LoadWeightRows(queues_.load, wfull, tensors_.weight, wrows_, H_);
    LocalTensor<float> bb = biasBuf_.Get<float>();
    timeseries_kernel::LoadAligned(queues_.load, bb, tensors_.bias, H_);

    // sig_c = sigmoid(c) is time-constant; compute once. c = wfull row IN+1.
    LocalTensor<float> sigc = sigcBuf_.Get<float>();
    LocalTensor<float> sg = sgTmpBuf_.Get<float>();
    timeseries_kernel::Sigmoid(sigc, wfull[(uint64_t)(IN_ + 1U) * H_], sg, H_);

    LocalTensor<float> wdiag = wfull[(uint64_t)IN_ * H_];  // diagonal recurrent w

    for (uint32_t i = 0; i < range.count; ++i) {
      ProcessBatch(range.start + i, wfull, bb, sigc, wdiag, sg);
    }
  }

 private:
  __aicore__ inline void ProcessBatch(uint32_t b,
                                      const LocalTensor<float>& wfull,
                                      const LocalTensor<float>& bb,
                                      const LocalTensor<float>& sigc,
                                      const LocalTensor<float>& wdiag,
                                      const LocalTensor<float>& sg) {
    LocalTensor<float> y = state_.position.Get<float>();
    LocalTensor<float> vel = state_.velocity.Get<float>();
    Duplicate(y, 0.0f, H_);
    Duplicate(vel, 0.0f, H_);

    LocalTensor<float> ub = state_.input.Get<float>();
    LocalTensor<float> pre = preBuf_.Get<float>();
    LocalTensor<float> arg = argBuf_.Get<float>();
    LocalTensor<float> wtmp = wtmpBuf_.Get<float>();
    LocalTensor<float> t = state_.activation.Get<float>();
    LocalTensor<float> acc = state_.acceleration.Get<float>();
    LocalTensor<float> wk = state_.scratch.Get<float>();

    for (uint32_t s = 0; s < L_; ++s) {
      // load x_s [IN] (length need not be 32B-aligned -> DataCopyPad)
      timeseries_kernel::LoadPadded(queues_.load, ub, tensors_.input[((uint64_t)b * L_ + s) * IN_], IN_);

      // arg = w (.) y + V x_s + b
      timeseries_kernel::Project(pre, ub, wfull, wtmp, IN_, H_, H_);   // pre = V x_s
      Mul(arg, wdiag, y, H_);               // arg = w (.) y
      Add(arg, arg, pre, H_);               // arg += V x_s
      Add(arg, arg, bb, H_);                // arg += b

      timeseries_kernel::Tanh(t, arg, sg, H_);                 // t = tanh(arg)

      // z = z - dt*sig_c*( tanh(arg) + alpha*y )
      Muls(acc, y, ALPHA, H_);              // acc = alpha*y
      Add(acc, acc, t, H_);                 // acc = tanh(arg) + alpha*y
      Mul(acc, acc, sigc, H_);              // acc = sig_c*(...)
      Muls(acc, acc, DT, H_);               // acc = dt*sig_c*(...)
      Sub(vel, vel, acc, H_);               // z = z - acc

      // y = y + dt*sig_c*z
      Mul(wk, sigc, vel, H_);               // wk = sig_c*z
      Muls(wk, wk, DT, H_);                 // wk = dt*sig_c*z
      Add(y, y, wk, H_);                    // y = y + wk

      // store out[b, s, :] = y
      timeseries_kernel::StorePadded(queues_.store, tensors_.output[((uint64_t)b * L_ + s) * H_], y, H_);
    }
  }

  TPipe pipe_;
  timeseries_kernel::ScanQueues queues_;
  TBuf<TPosition::VECCALC> wBuf_;
  TBuf<TPosition::VECCALC> biasBuf_;
  TBuf<TPosition::VECCALC> sigcBuf_;
  TBuf<TPosition::VECCALC> preBuf_;
  TBuf<TPosition::VECCALC> argBuf_;
  TBuf<TPosition::VECCALC> wtmpBuf_;
  TBuf<TPosition::VECCALC> sgTmpBuf_;
  timeseries_kernel::OscillatorStateBuffers state_;
  timeseries_kernel::ScanTensors tensors_;
  uint32_t B_ = 0;
  uint32_t L_ = 0;
  uint32_t IN_ = 0;
  uint32_t H_ = 0;
  uint32_t wrows_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void unicornn_scan_fused(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tilingData, tiling);
  UnicornnScanFusedKernel op;
  op.Init(x, weight, bias, output,
          reinterpret_cast<const UnicornnScanFusedTiling*>(&tilingData));
  op.Process();
}
