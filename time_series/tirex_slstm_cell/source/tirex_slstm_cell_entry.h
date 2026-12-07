/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_TIREX_SLSTM_CELL_ENTRY_H
#define TIME_SERIES_TIREX_SLSTM_CELL_ENTRY_H

#include "kernel_operator.h"

namespace {

struct TirexSlstmCellTiling {
  uint32_t batch;
  uint32_t seq_len;
  uint32_t hidden_dim;
  uint32_t num_heads;
  uint32_t head_dim;
};

class TirexSlstmCellLayout {
 protected:
  __aicore__ inline void InitGlobalBuffers(GM_ADDR input, GM_ADDR recurrentKernel, GM_ADDR bias,
                                           GM_ADDR initialState, GM_ADDR output, GM_ADDR finalState,
                                           const TirexSlstmCellTiling& tiling) {
    batch_ = tiling.batch;
    seqLen_ = tiling.seq_len;
    hidden_ = tiling.hidden_dim;
    numHeads_ = tiling.num_heads;
    headDim_ = tiling.head_dim;

    const uint64_t batchHidden = static_cast<uint64_t>(batch_) * hidden_;
    const uint64_t outputLength = batchHidden * seqLen_;
    const uint64_t recurrentLength = static_cast<uint64_t>(numHeads_) * headDim_ * 4U * headDim_;
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), 4U * outputLength);
    recurrentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(recurrentKernel), recurrentLength);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias), 4ULL * hidden_);
    initialStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initialState), 4U * batchHidden);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), outputLength);
    finalStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(finalState), 4U * batchHidden);
  }

  __aicore__ inline uint32_t StateIndex(uint32_t state, uint32_t b, uint32_t h) const {
    return (state * batch_ + b) * hidden_ + h;
  }

  __aicore__ inline uint32_t OutputIndex(uint32_t b, uint32_t s, uint32_t h) const {
    return (b * seqLen_ + s) * hidden_ + h;
  }

  __aicore__ inline uint32_t InputIndex(uint32_t b, uint32_t s, uint32_t gate, uint32_t h) const {
    return (b * seqLen_ + s) * (4U * hidden_) + gate * hidden_ + h;
  }

  AscendC::GlobalTensor<float> inputGm_;
  AscendC::GlobalTensor<float> recurrentGm_;
  AscendC::GlobalTensor<float> biasGm_;
  AscendC::GlobalTensor<float> initialStateGm_;
  AscendC::GlobalTensor<float> outputGm_;
  AscendC::GlobalTensor<float> finalStateGm_;
  uint32_t batch_ = 0;
  uint32_t seqLen_ = 0;
  uint32_t hidden_ = 0;
  uint32_t numHeads_ = 0;
  uint32_t headDim_ = 0;
};

template <typename Kernel, typename TilingData>
__aicore__ inline void RunTirexSlstmCell(GM_ADDR input, GM_ADDR recurrentKernel, GM_ADDR bias, GM_ADDR initialState,
                                       GM_ADDR output, GM_ADDR finalState, const TilingData& tiling)
{
  Kernel op;
  op.Init(input, recurrentKernel, bias, initialState, output, finalState,
          reinterpret_cast<const TirexSlstmCellTiling*>(&tiling));
  op.Process();
}

} // namespace

#endif // TIME_SERIES_TIREX_SLSTM_CELL_ENTRY_H
