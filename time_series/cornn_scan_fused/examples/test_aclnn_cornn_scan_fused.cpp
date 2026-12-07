/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_cornn_scan_fused.h"
#include "../../common/recurrent_scan_probe.h"

namespace {

using namespace timeseries_examples;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

constexpr float DT = 0.042f;
constexpr float GAMMA = 1.0f;
constexpr float EPS = 1.0f;

// Faithful CPU oracle of one coRNN cell (Rusch & Mishra ICLR'21, IMEX), per timestep:
//   pre = Wy y + Wz z + V x_s + b
//   z   = z + dt*( tanh(pre) - gamma*y - eps*z )
//   y   = y + dt*z
// x   : [B, L, IN]
// wt  : [2H+IN, H]  column-packed transposed weight:
//         wt[0:H,:]=Wy, wt[H:2H,:]=Wz, wt[2H:2H+IN,:]=V
// bias: [H]
// out : [B, L, H]  (= y)
void Ref(int64_t B, int64_t L, int64_t IN, int64_t H,
         const std::vector<float>& x, const std::vector<float>& wt,
         const std::vector<float>& bias, std::vector<float>& out) {
  const int64_t Din = 2 * H + IN;
  std::vector<float> y(H), z(H), zc(Din), pre(H);
  for (int64_t b = 0; b < B; ++b) {
    std::fill(y.begin(), y.end(), 0.0f);
    std::fill(z.begin(), z.end(), 0.0f);
    for (int64_t s = 0; s < L; ++s) {
      for (int64_t k = 0; k < H; ++k) { zc[k] = y[k]; zc[H + k] = z[k]; }
      for (int64_t k = 0; k < IN; ++k) zc[2 * H + k] = x[((b * L) + s) * IN + k];
      for (int64_t m = 0; m < H; ++m) {
        float acc = 0.0f;
        for (int64_t c = 0; c < Din; ++c) acc += zc[c] * wt[c * H + m];
        pre[m] = acc + bias[m];
      }
      for (int64_t k = 0; k < H; ++k) {
        const float dz = std::tanh(pre[k]) - GAMMA * y[k] - EPS * z[k];
        z[k] = z[k] + DT * dz;
        y[k] = y[k] + DT * z[k];
        out[((b * L) + s) * H + k] = y[k];
      }
    }
  }
}

int RunCase(ScanShape shape, int repeats, bool check) {
  return VerifyScan(shape, {2 * shape.hidden + shape.input, shape.hidden}, shape.hidden, repeats, check, Ref,
      aclnnCornnScanFusedGetWorkspaceSize, aclnnCornnScanFused, "aclnnCornnScanFused", 1.0e-3f);
}

}  // namespace

int main(int argc, char** argv) {
  return timeseries_examples::RunScanProbe(argc, argv, RunCase);
}
