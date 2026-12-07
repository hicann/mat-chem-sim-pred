/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_unicornn_scan_fused.h"
#include "../../common/recurrent_scan_probe.h"

namespace {

using namespace timeseries_examples;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

constexpr float DT = 0.042f;
constexpr float ALPHA = 1.0f;

// Faithful CPU oracle of one UnICORNN cell (Rusch & Mishra ICML'21), per timestep:
//   arg   = w (.) y + V x_s + b   (w diagonal recurrent)
//   sig_c = sigmoid(c)
//   z     = z - dt*sig_c*( tanh(arg) + alpha*y )
//   y     = y + dt*sig_c*z
// x   : [B, L, IN]
// wt  : [IN+2, H]  column-packed transposed weight:
//         wt[0:IN,:]=V, wt[IN,:]=w (diag), wt[IN+1,:]=c (control)
// bias: [H] = b
// out : [B, L, H]  (= y)
void Ref(int64_t B, int64_t L, int64_t IN, int64_t H,
         const std::vector<float>& x, const std::vector<float>& wt,
         const std::vector<float>& bias, std::vector<float>& out) {
  std::vector<float> y(H), z(H), sigc(H), vx(H);
  for (int64_t m = 0; m < H; ++m) sigc[m] = Sigmoid(wt[(IN + 1) * H + m]);
  for (int64_t b = 0; b < B; ++b) {
    std::fill(y.begin(), y.end(), 0.0f);
    std::fill(z.begin(), z.end(), 0.0f);
    for (int64_t s = 0; s < L; ++s) {
      for (int64_t m = 0; m < H; ++m) {
        float acc = 0.0f;
        for (int64_t k = 0; k < IN; ++k) acc += x[((b * L) + s) * IN + k] * wt[k * H + m];
        vx[m] = acc;
      }
      for (int64_t m = 0; m < H; ++m) {
        const float arg = wt[IN * H + m] * y[m] + vx[m] + bias[m];
        z[m] = z[m] - DT * sigc[m] * (std::tanh(arg) + ALPHA * y[m]);
        y[m] = y[m] + DT * sigc[m] * z[m];
        out[((b * L) + s) * H + m] = y[m];
      }
    }
  }
}

int RunCase(ScanShape shape, int repeats, bool check) {
  return VerifyScan(shape, {shape.input + 2, shape.hidden}, shape.hidden, repeats, check, Ref,
      aclnnUnicornnScanFusedGetWorkspaceSize, aclnnUnicornnScanFused, "aclnnUnicornnScanFused", 1.0e-3f);
}

}  // namespace

int main(int argc, char** argv) {
  return timeseries_examples::RunScanProbe(argc, argv, RunCase);
}
