/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_sru_scan_fused.h"
#include "../../common/recurrent_scan_probe.h"

namespace {

using namespace timeseries_examples;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// CPU oracle: SRU
void Ref(int64_t B, int64_t L, int64_t IN, int64_t H,
         const std::vector<float>& x, const std::vector<float>& wt,
         const std::vector<float>& bias, std::vector<float>& out) {
  std::vector<float> c(H, 0.0f), xtv(H), fv(H), rv(H);
  for (int64_t bb = 0; bb < B; ++bb) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int64_t s = 0; s < L; ++s) {
      for (int64_t m = 0; m < H; ++m) {
        float ax=0, af=0, ar=0;
        for (int64_t k = 0; k < IN; ++k) {
          float xv = x[((bb*L)+s)*IN+k];
          ax += xv * wt[k*H+m];
          af += xv * wt[(IN+k)*H+m];
          ar += xv * wt[(2*IN+k)*H+m];
        }
        xtv[m] = ax;
        fv[m] = Sigmoid(af + bias[m]*c[m] + bias[2*H+m]);
        rv[m] = Sigmoid(ar + bias[H+m]*c[m] + bias[3*H+m]);
      }
      for (int64_t m = 0; m < H; ++m) {
        c[m] = fv[m]*c[m] + (1.0f-fv[m])*xtv[m];
        float h = rv[m]*std::tanh(c[m]) + (1.0f-rv[m])*xtv[m];
        out[((bb*L)+s)*H+m] = h;
      }
    }
  }
}

int RunCase(ScanShape shape, int repeats, bool check) {
  return VerifyScan(shape, {3 * shape.input, shape.hidden}, 4 * shape.hidden, repeats, check, Ref,
      aclnnSruScanFusedGetWorkspaceSize, aclnnSruScanFused, "aclnnSruScanFused", 0.0f);
}

}  // namespace

int main(int argc, char** argv) {
  return timeseries_examples::RunScanProbe(argc, argv, RunCase);
}
