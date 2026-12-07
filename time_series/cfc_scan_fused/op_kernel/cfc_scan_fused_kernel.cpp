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

// CfC (Closed-form Continuous-time, Hasani et al. 2022) fused sequence scan, fp32.
//
// Fuses the launch-bound per-timestep CfC recurrence into a single kernel launch.
// Per batch b and timestep s (state h in R^H, input x_s in R^IN):
//
//   z    = concat(h, x_s)                         (len H+IN)
//   ff1  = tanh   (Wf1 z + bf1)                    candidate A  (len H)
//   ff2  = tanh   (Wf2 z + bf2)                    candidate B  (len H)
//   gate = sigmoid(Wt  z + bt )                    time-interp  (len H)
//   h    = ff1 * (1 - gate) + ff2 * gate
//   out[b, s, :] = h
//
// h feeds back through tanh/sigmoid each step, so there is no parallel/chunked
// form. Batches are independent: each AI core owns a contiguous slab of batches
// and runs its whole time loop locally, holding h in UB -- no SyncAll, no GM
// state round-trip, no workspace.
//
// `weight` is the transposed, column-packed projection [H+IN, 3H]:
//   weight[:, 0:H]   = Wf1.T   (candidate A on z)
//   weight[:, H:2H]  = Wf2.T   (candidate B on z)
//   weight[:, 2H:3H] = Wt.T    (time-interp gate on z)
// so each projection is an axpy accumulation over the H+IN contraction axis,
// matching the transposed-weight convention of the GRU / TiRex / LEM kernels.
// `bias` is [3H] = concat(bf1, bf2, bt).

struct CfcScanFusedTiling {
  uint32_t batch;    // B
  uint32_t length;   // L
  uint32_t in_size;  // IN
  uint32_t hidden;   // H
};

class CfcScanFusedKernel {
 public:
  __aicore__ inline CfcScanFusedKernel() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                              GM_ADDR output, const CfcScanFusedTiling* t) {
    B_ = t->batch;
    L_ = t->length;
    IN_ = t->in_size;
    H_ = t->hidden;
    din_ = H_ + IN_;
    w3_ = 3U * H_;

    tensors_.input.SetGlobalBuffer((__gm__ float*)x, (uint64_t)B_ * L_ * IN_);
    tensors_.weight.SetGlobalBuffer((__gm__ float*)weight, (uint64_t)din_ * w3_);
    tensors_.bias.SetGlobalBuffer((__gm__ float*)bias, w3_);
    tensors_.output.SetGlobalBuffer((__gm__ float*)output, (uint64_t)B_ * L_ * H_);

    const uint32_t ldMax = (din_ > w3_) ? din_ : w3_;
    queues_.Init(pipe_, ldMax, H_);

    pipe_.InitBuffer(wBuf_, (uint64_t)din_ * w3_ * sizeof(float));
    pipe_.InitBuffer(biasBuf_, w3_ * sizeof(float));
    pipe_.InitBuffer(preBuf_, w3_ * sizeof(float));
    pipe_.InitBuffer(wtmpBuf_, w3_ * sizeof(float));
    pipe_.InitBuffer(sgTmpBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(zBuf_, din_ * sizeof(float));
    pipe_.InitBuffer(uBuf_, IN_ * sizeof(float));
    pipe_.InitBuffer(hBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(ff1Buf_, H_ * sizeof(float));
    pipe_.InitBuffer(ff2Buf_, H_ * sizeof(float));
    pipe_.InitBuffer(gBuf_, H_ * sizeof(float));
    pipe_.InitBuffer(omBuf_, H_ * sizeof(float));
  }

  __aicore__ inline void Process() {
    const uint32_t blocks = GetBlockNum();
    const auto range = timeseries_kernel::SplitGroups(B_, blocks == 0U ? 1U : blocks, GetBlockIdx());

    // Persistent UB residents: full weight [din,3H] and bias[3H].
    LocalTensor<float> wfull = wBuf_.Get<float>();
    timeseries_kernel::LoadWeightRows(queues_.load, wfull, tensors_.weight, din_, w3_);
    LocalTensor<float> bb = biasBuf_.Get<float>();
    timeseries_kernel::LoadAligned(queues_.load, bb, tensors_.bias, w3_);

    for (uint32_t i = 0; i < range.count; ++i) {
      ProcessBatch(range.start + i, wfull, bb);
    }
  }

 private:
  __aicore__ inline void ProcessBatch(uint32_t b,
                                      const LocalTensor<float>& wfull,
                                      const LocalTensor<float>& bb) {
    LocalTensor<float> h = hBuf_.Get<float>();
    Duplicate(h, 0.0f, H_);

    LocalTensor<float> z = zBuf_.Get<float>();
    LocalTensor<float> ub = uBuf_.Get<float>();
    LocalTensor<float> pre = preBuf_.Get<float>();
    LocalTensor<float> wtmp = wtmpBuf_.Get<float>();
    LocalTensor<float> sg = sgTmpBuf_.Get<float>();
    LocalTensor<float> ff1 = ff1Buf_.Get<float>();
    LocalTensor<float> ff2 = ff2Buf_.Get<float>();
    LocalTensor<float> g = gBuf_.Get<float>();
    LocalTensor<float> om = omBuf_.Get<float>();

    for (uint32_t s = 0; s < L_; ++s) {
      // load x_s [IN] (length need not be 32B-aligned -> DataCopyPad)
      timeseries_kernel::LoadPadded(queues_.load, ub, tensors_.input[((uint64_t)b * L_ + s) * IN_], IN_);

      // z = concat(h, x_s); project all 3 heads at once over cols[0:3H]
      Adds(z[0], h, 0.0f, H_);
      Adds(z[H_], ub, 0.0f, IN_);
      timeseries_kernel::Project(pre, z, wfull, wtmp, din_, w3_, w3_);
      Add(pre, pre, bb, w3_);

      timeseries_kernel::Tanh(ff1, pre[0], sg, H_);        // ff1  = tanh(cand A)
      timeseries_kernel::Tanh(ff2, pre[H_], sg, H_);       // ff2  = tanh(cand B)
      timeseries_kernel::Sigmoid(g, pre[2U * H_], sg, H_); // gate = sigmoid(time-interp)

      // h = ff1*(1-gate) + ff2*gate
      Muls(om, g, -1.0f, H_);
      Adds(om, om, 1.0f, H_);           // om = 1 - gate
      Mul(ff1, ff1, om, H_);            // ff1*(1-gate)
      Mul(ff2, ff2, g, H_);             // ff2*gate
      Add(h, ff1, ff2, H_);             // h = ff1*(1-gate) + ff2*gate

      // store out[b, s, :] = h
      timeseries_kernel::StorePadded(queues_.store, tensors_.output[((uint64_t)b * L_ + s) * H_], h, H_);
    }
  }

  TPipe pipe_;
  timeseries_kernel::ScanQueues queues_;
  TBuf<TPosition::VECCALC> wBuf_;
  TBuf<TPosition::VECCALC> biasBuf_;
  TBuf<TPosition::VECCALC> preBuf_;
  TBuf<TPosition::VECCALC> wtmpBuf_;
  TBuf<TPosition::VECCALC> sgTmpBuf_;
  TBuf<TPosition::VECCALC> zBuf_;
  TBuf<TPosition::VECCALC> uBuf_;
  TBuf<TPosition::VECCALC> hBuf_;
  TBuf<TPosition::VECCALC> ff1Buf_;
  TBuf<TPosition::VECCALC> ff2Buf_;
  TBuf<TPosition::VECCALC> gBuf_;
  TBuf<TPosition::VECCALC> omBuf_;

  timeseries_kernel::ScanTensors tensors_;
  uint32_t B_ = 0;
  uint32_t L_ = 0;
  uint32_t IN_ = 0;
  uint32_t H_ = 0;
  uint32_t din_ = 0;
  uint32_t w3_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void cfc_scan_fused(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tilingData, tiling);
  CfcScanFusedKernel op;
  op.Init(x, weight, bias, output,
          reinterpret_cast<const CfcScanFusedTiling*>(&tilingData));
  op.Process();
}
