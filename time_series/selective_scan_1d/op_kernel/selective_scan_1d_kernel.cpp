/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/kernel_group_utils.h"

using namespace AscendC;

namespace {

struct SelectiveScanTiling {
  uint32_t batch;
  uint32_t length;
  uint32_t dim;
  uint32_t state;
};

// Selective scan (Mamba SSM core):
//   state[n] = exp(delta*A[d,n]) * state[n] + delta*B[t,n]*u
//   y        = sum_n state[n]*C[t,n] + u*D[d]
// Vectorized over the N (state) dimension: the per-channel A-row stays resident
// in UB, B/C rows are streamed via DataCopy (coalesced) instead of 32 scalar
// GM loads/step, and exp/mul/add/reduce run on the vector unit. Hardware Exp
// also removes the polynomial-approx error of the previous scalar kernel.
class SelectiveScan1DKernel {
 public:
  __aicore__ inline SelectiveScan1DKernel() = default;

  __aicore__ inline void Init(
      GM_ADDR u, GM_ADDR delta, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
      GM_ADDR output, const SelectiveScanTiling& shape) {
    batch_ = shape.batch;
    length_ = shape.length;
    dim_ = shape.dim;
    state_ = shape.state;
    const uint64_t steps = static_cast<uint64_t>(batch_) * length_;
    uGm_.SetGlobalBuffer((__gm__ float*)u, steps * dim_);
    deltaGm_.SetGlobalBuffer((__gm__ float*)delta, steps * dim_);
    aGm_.SetGlobalBuffer((__gm__ float*)a, static_cast<uint64_t>(dim_) * state_);
    bGm_.SetGlobalBuffer((__gm__ float*)b, steps * state_);
    cGm_.SetGlobalBuffer((__gm__ float*)c, steps * state_);
    dGm_.SetGlobalBuffer((__gm__ float*)d, dim_);
    outputGm_.SetGlobalBuffer((__gm__ float*)output, steps * dim_);

    const uint32_t rowBytes = ((state_ + 7U) / 8U) * 32U;
    pipe_.InitBuffer(aQue_, 1, rowBytes);
    pipe_.InitBuffer(bQue_, 2, rowBytes);
    pipe_.InitBuffer(cQue_, 2, rowBytes);
    pipe_.InitBuffer(stateBuf_, rowBytes);
    pipe_.InitBuffer(tmpBuf_, rowBytes);
    pipe_.InitBuffer(workBuf_, rowBytes < 256U ? 256U : rowBytes);
    pipe_.InitBuffer(redBuf_, 32U);
    pipe_.InitBuffer(outputQue_, 1, 32U);
  }

  __aicore__ inline void Process() {
    const uint32_t groups = static_cast<uint32_t>(static_cast<uint64_t>(batch_) * dim_);
    const uint32_t blockNum = GetBlockNum();
    if (blockNum == 0U) {
      return;
    }
    const auto range = timeseries_kernel::SplitGroups(groups, blockNum, GetBlockIdx());
    for (uint32_t i = 0; i < range.count; ++i) {
      ProcessGroup(range.start + i);
    }
  }

 private:
  __aicore__ inline void LoadRow(const LocalTensor<float>& dst, const GlobalTensor<float>& src, uint64_t start) {
    if (state_ % 8U == 0) {
      DataCopy(dst, src[start], state_);
    } else {
      // Copy only the logical row, even at the end of the allocation.
      DataCopyExtParams params{1, state_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0F};
      DataCopyPad(dst, src[start], params, pad);
    }
  }

  __aicore__ inline void StoreResult(uint64_t offset, float value) {
    // Adjacent channels can belong to different cores. Avoid competing scalar cache-line writes.
    LocalTensor<float> result = outputQue_.AllocTensor<float>();
    // Produce the UB value on the vector pipe so VECOUT synchronizes it with MTE3.
    Duplicate(result, value, 1);
    outputQue_.EnQue(result);
    result = outputQue_.DeQue<float>();
    DataCopyExtParams params{1, sizeof(float), 0, 0, 0};
    DataCopyPad(outputGm_[offset], result, params);
    outputQue_.FreeTensor(result);
  }

  __aicore__ inline void ProcessGroup(uint32_t group) {
    const uint32_t batch = group / dim_;
    const uint32_t dim = group % dim_;

    LocalTensor<float> aRow = aQue_.AllocTensor<float>();
    LoadRow(aRow, aGm_, static_cast<uint64_t>(dim) * state_);
    aQue_.EnQue(aRow);
    aRow = aQue_.DeQue<float>();

    const float dval = dGm_.GetValue(dim);
    LocalTensor<float> state = stateBuf_.Get<float>();
    Duplicate(state, 0.0f, state_);
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    LocalTensor<float> red = redBuf_.Get<float>();
    LocalTensor<float> work = workBuf_.Get<float>();

    for (uint32_t t = 0; t < length_; ++t) {
      const uint64_t step = static_cast<uint64_t>(batch) * length_ + t;
      const uint64_t uOff = step * dim_ + dim;
      const uint64_t sOff = step * state_;
      const float uv = uGm_.GetValue(uOff);
      const float dv = deltaGm_.GetValue(uOff);

      LocalTensor<float> bRow = bQue_.AllocTensor<float>();
      LoadRow(bRow, bGm_, sOff);
      bQue_.EnQue(bRow);
      bRow = bQue_.DeQue<float>();

      LocalTensor<float> cRow = cQue_.AllocTensor<float>();
      LoadRow(cRow, cGm_, sOff);
      cQue_.EnQue(cRow);
      cRow = cQue_.DeQue<float>();

      // dA = exp(dv * A[d,:]);  state = dA*state
      Muls(tmp, aRow, dv, state_);
      Exp(tmp, tmp, state_);
      Mul(state, state, tmp, state_);
      // state += (dv*uv) * B[t,:]
      Muls(tmp, bRow, dv * uv, state_);
      Add(state, state, tmp, state_);
      // y = sum_n state*C[t,:] + uv*D[d]
      Mul(tmp, state, cRow, state_);
      ReduceSum<float>(red, tmp, work, state_);
      pipe_barrier(PIPE_ALL);
      StoreResult(uOff, red.GetValue(0) + uv * dval);

      bQue_.FreeTensor(bRow);
      cQue_.FreeTensor(cRow);
    }
    aQue_.FreeTensor(aRow);
  }

  TPipe pipe_;
  TQue<TPosition::VECIN, 1> aQue_;
  TQue<TPosition::VECIN, 2> bQue_;
  TQue<TPosition::VECIN, 2> cQue_;
  TQue<TPosition::VECOUT, 1> outputQue_;
  TBuf<TPosition::VECCALC> stateBuf_;
  TBuf<TPosition::VECCALC> tmpBuf_;
  TBuf<TPosition::VECCALC> workBuf_;
  TBuf<TPosition::VECCALC> redBuf_;

  GlobalTensor<float> uGm_;
  GlobalTensor<float> deltaGm_;
  GlobalTensor<float> aGm_;
  GlobalTensor<float> bGm_;
  GlobalTensor<float> cGm_;
  GlobalTensor<float> dGm_;
  GlobalTensor<float> outputGm_;
  uint32_t batch_ = 0;
  uint32_t length_ = 0;
  uint32_t dim_ = 0;
  uint32_t state_ = 0;
};

}  // namespace

#ifndef SELECTIVE_SCAN_OPP
extern "C" __global__ __aicore__ void selective_scan1_d(
    GM_ADDR u, GM_ADDR delta, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  SelectiveScan1DKernel op;
  const auto* raw = reinterpret_cast<const __gm__ SelectiveScanTiling*>(tiling);
  const SelectiveScanTiling shape{raw->batch, raw->length, raw->dim, raw->state};
  op.Init(u, delta, a, b, c, d, output, shape);
  op.Process();
}
#endif
