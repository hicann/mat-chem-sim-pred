/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_ltc_scan_fused.h"
#include "../../common/recurrent_scan_probe.h"

namespace {

using namespace timeseries_examples;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

constexpr float DT = 0.042f;
constexpr int K_UNFOLD = 6;

void UnfoldState(int64_t H, const std::vector<float>& wt, const std::vector<float>& bias,
                 const std::vector<float>& wx, std::vector<float>& h) {
  const float* bb = bias.data();
  const float* gleak = bias.data() + H;
  const float* Eleak = bias.data() + 2 * H;
  const float* cm = bias.data() + 3 * H;
  const float* Acond = bias.data() + 4 * H;
  for (int u = 0; u < K_UNFOLD; ++u) {
    for (int64_t m = 0; m < H; ++m) {
      float acc = 0.0f;
      for (int64_t c = 0; c < H; ++c) acc += h[c] * wt[c * H + m];
      const float f = Sigmoid(acc + wx[m] + bb[m]);
      const float cmdt = cm[m] / DT;
      h[m] = (cmdt * h[m] + gleak[m] * Eleak[m] + f * Acond[m]) / (cmdt + gleak[m] + f);
    }
  }
}

// Faithful CPU oracle of one LTC cell (Hasani et al. AAAI'21, fused ODE solver), per
// timestep with K inner unfolds:
//   wx = W_in x_s
//   repeat K: pre = W_rec h + wx + b; f = sigmoid(pre);
//             h = (cm/dt*h + gleak*Eleak + f*A) / (cm/dt + gleak + f)
// x   : [B, L, IN]
// wt  : [H+IN, H]  column-packed transposed weight: wt[0:H,:]=W_rec, wt[H:H+IN,:]=W_in
// bias: [5H] packed per-neuron: [ b | gleak | Eleak | cm | A ]
// out : [B, L, H]  (= h)
void Ref(int64_t B, int64_t L, int64_t IN, int64_t H,
         const std::vector<float>& x, const std::vector<float>& wt,
         const std::vector<float>& bias, std::vector<float>& out) {
  std::vector<float> h(H), wx(H);
  for (int64_t b = 0; b < B; ++b) {
    std::fill(h.begin(), h.end(), 0.0f);
    for (int64_t s = 0; s < L; ++s) {
      for (int64_t m = 0; m < H; ++m) {
        float acc = 0.0f;
        for (int64_t k = 0; k < IN; ++k) acc += x[((b * L) + s) * IN + k] * wt[(H + k) * H + m];
        wx[m] = acc;
      }
      UnfoldState(H, wt, bias, wx, h);
      for (int64_t m = 0; m < H; ++m) out[((b * L) + s) * H + m] = h[m];
    }
  }
}


void SetStableBias(std::vector<float>& bias, int64_t hidden) {
  // gleak and cm must be positive for a stable denominator.
  for (int64_t i = 0; i < hidden; ++i) {
    bias[hidden + i] = 0.5f + (i % 7) * 0.05f;
    bias[3 * hidden + i] = 0.5f + (i % 5) * 0.06f;
  }
}
int RunCase(ScanShape shape, int repeats, bool check) {
  return VerifyScan(shape, {shape.hidden + shape.input, shape.hidden}, 5 * shape.hidden, repeats, check, Ref,
      aclnnLtcScanFusedGetWorkspaceSize, aclnnLtcScanFused, "aclnnLtcScanFused", 1.0e-3f, SetStableBias);
}

}  // namespace

int main(int argc, char** argv) {
  return timeseries_examples::RunScanProbe(argc, argv, RunCase);
}
