/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_cfc_scan_fused.h"
#include "../../common/recurrent_scan_probe.h"

namespace {

using namespace timeseries_examples;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Faithful CPU oracle of one CfC cell (Hasani et al. 2022, closed-form), per timestep:
//   z    = [h; x_s]
//   ff1  = tanh   (Wf1 z + bf1)
//   ff2  = tanh   (Wf2 z + bf2)
//   gate = sigmoid(Wt  z + bt )
//   h    = ff1*(1-gate) + ff2*gate
// x   : [B, L, IN]
// wt  : [H+IN, 3H]  column-packed transposed weight:
//         wt[:,0:H]=Wf1, wt[:,H:2H]=Wf2, wt[:,2H:3H]=Wt(gate)
// bias: [3H] = [bf1 | bf2 | bt]
// out : [B, L, H]
void Ref(int64_t B, int64_t L, int64_t IN, int64_t H,
         const std::vector<float>& x, const std::vector<float>& wt,
         const std::vector<float>& bias, std::vector<float>& out) {
  const int64_t Din = H + IN;
  const int64_t w3 = 3 * H;
  std::vector<float> h(H), z(Din), pre(w3);
  for (int64_t b = 0; b < B; ++b) {
    std::fill(h.begin(), h.end(), 0.0f);
    for (int64_t s = 0; s < L; ++s) {
      for (int64_t k = 0; k < H; ++k) z[k] = h[k];
      for (int64_t k = 0; k < IN; ++k) z[H + k] = x[((b * L) + s) * IN + k];
      for (int64_t m = 0; m < w3; ++m) {
        float acc = 0.0f;
        for (int64_t c = 0; c < Din; ++c) acc += z[c] * wt[c * w3 + m];
        pre[m] = acc + bias[m];
      }
      for (int64_t k = 0; k < H; ++k) {
        const float ff1 = std::tanh(pre[k]);
        const float ff2 = std::tanh(pre[H + k]);
        const float g = Sigmoid(pre[2 * H + k]);
        h[k] = ff1 * (1.0f - g) + ff2 * g;
        out[((b * L) + s) * H + k] = h[k];
      }
    }
  }
}

int RunCase(ScanShape shape, int repeats, bool check) {
  return VerifyScan(shape, {shape.hidden + shape.input, 3 * shape.hidden}, 3 * shape.hidden, repeats, check, Ref,
      aclnnCfcScanFusedGetWorkspaceSize, aclnnCfcScanFused, "aclnnCfcScanFused", 1.0e-3f);
}

}  // namespace

int main(int argc, char** argv) {
  return timeseries_examples::RunScanProbe(argc, argv, RunCase);
}
