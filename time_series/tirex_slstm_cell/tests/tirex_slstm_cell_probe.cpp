/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_tirex_slstm_cell.h"
#include "../../common/recurrent_scan_probe.h"

#include <cstdlib>

namespace {

using namespace timeseries_examples;

float LogSigmoid(float x) { if (x > 15.0f) x = 15.0f; return -std::log1p(std::exp(-x)); }
float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
void ComputeRawGates(int64_t b, int64_t s, int64_t S, int64_t H, int64_t Hd,
                     int64_t headStart, int64_t pos,
                     const std::vector<float>& input, const std::vector<float>& R,
                     const std::vector<float>& bias, const std::vector<float>& init,
                     const std::vector<float>& out, float (&raw)[4]) {
  const int64_t h = headStart + pos;
  for (int64_t g = 0; g < 4; ++g) {
    raw[g] = input[(b * S + s) * (4 * H) + g * H + h] + bias[g * H + h];
    for (int64_t j = 0; j < Hd; ++j) {
      const float prev = (s == 0) ? init[b * H + headStart + j] : out[(b * S + s - 1) * H + headStart + j];
      raw[g] += prev * R[(headStart + j) * (4 * Hd) + g * Hd + pos];
    }
  }
}

void Ref(int64_t B, int64_t S, int64_t H, int64_t Hd, const std::vector<float>& input,
         const std::vector<float>& R, const std::vector<float>& bias, const std::vector<float>& init,
         std::vector<float>& out, std::vector<float>& final) {
  final = init;
  for (int64_t b = 0; b < B; ++b) {
    bool initialNAllZero = true;
    for (int64_t h = 0; h < H; ++h) if (init[(2 * B + b) * H + h] != 0.0f) initialNAllZero = false;
    for (int64_t s = 0; s < S; ++s) {
      int64_t headStart = 0;
      int64_t pos = 0;
      for (int64_t h = 0; h < H; ++h) {
        float raw[4] = {};
        ComputeRawGates(b, s, S, H, Hd, headStart, pos, input, R, bias, init, out, raw);
        float prevC = final[(1 * B + b) * H + h];
        float prevN = final[(2 * B + b) * H + h];
        float prevM = final[(3 * B + b) * H + h];
        float logfplusm = prevM + LogSigmoid(raw[1]);
        float mnew = (s == 0 && initialNAllZero) ? raw[0] : std::max(raw[0], logfplusm);
        float igate = std::min(std::exp(raw[0] - mnew), 1.0f);
        float fgate = std::min(std::exp(logfplusm - mnew), 1.0f);
        float zgate = std::tanh(raw[2]);
        float ogate = Sigmoid(raw[3]);
        float cnew = fgate * prevC + igate * zgate;
        float nnew = fgate * prevN + igate;
        float hnew = ogate * cnew / (nnew == 0.0f ? 1.0e-6f : nnew);
        out[(b * S + s) * H + h] = hnew;
        final[(0 * B + b) * H + h] = hnew;
        final[(1 * B + b) * H + h] = cnew;
        final[(2 * B + b) * H + h] = nnew;
        final[(3 * B + b) * H + h] = mnew;
        if (++pos == Hd) {
          pos = 0;
          headStart += Hd;
        }
      }
    }
  }
}
bool RunOnDevice(int64_t B, int64_t S, int64_t H, int64_t Heads, int64_t Hd, int repeats,
                 const std::vector<float>& input, const std::vector<float>& R,
                 const std::vector<float>& bias, const std::vector<float>& init,
                 std::vector<float>& out, std::vector<float>& final) {
  DeviceBuffer dInput, dR, dBias, dInit, dOut, dFinal;
  if (!dInput.CopyFrom(input) || !dR.CopyFrom(R) || !dBias.CopyFrom(bias) || !dInit.CopyFrom(init) ||
      !dOut.Allocate(out.size() * sizeof(float)) || !dFinal.Allocate(final.size() * sizeof(float))) {
    return false;
  }
  Tensor i({B, S, 4 * H}, ACL_FLOAT, dInput.Get());
  Tensor r({Heads, Hd, 4 * Hd}, ACL_FLOAT, dR.Get());
  Tensor b({4 * H}, ACL_FLOAT, dBias.Get());
  Tensor initial({4, B, H}, ACL_FLOAT, dInit.Get());
  Tensor y({B, S, H}, ACL_FLOAT, dOut.Get());
  Tensor state({4, B, H}, ACL_FLOAT, dFinal.Get());
  if (!i.IsValid() || !r.IsValid() || !b.IsValid() || !initial.IsValid() || !y.IsValid() || !state.IsValid()) {
    return false;
  }
  auto prepare = [&](uint64_t* bytes, aclOpExecutor** executor) {
    return ProbeRuntime::CheckStatus(aclnnTirexSlstmCellGetWorkspaceSize(
        i.Get(), r.Get(), b.Get(), initial.Get(), y.Get(), state.Get(), bytes, executor),
        "aclnnTirexSlstmCellGetWorkspaceSize");
  };
  auto launch = [](void* workspace, uint64_t bytes, aclOpExecutor* executor, aclrtStream stream) {
    return ProbeRuntime::CheckStatus(aclnnTirexSlstmCell(workspace, bytes, executor, stream), "aclnnTirexSlstmCell");
  };
  double meanMs = 0;
  if (!MeasureScan(prepare, launch, repeats, meanMs)) {
    return false;
  }
  if (repeats > 0) {
    std::cout << "PERF B=" << B << " S=" << S << " H=" << H << " avg_ms=" << meanMs << std::endl;
  }
  return dOut.CopyTo(out) && dFinal.CopyTo(final);
}

int RunCase(int64_t B, int64_t S, int64_t H, int64_t Heads, int64_t Hd, int repeats, bool check) {
  std::vector<float> input(B * S * 4 * H), R(Heads * Hd * 4 * Hd), bias(4 * H);
  std::vector<float> init(4 * B * H), out(B * S * H), final(4 * B * H);
  std::vector<float> refOut(B * S * H), refFinal(4 * B * H);
  FillScanInput<17>(input, 8, 0.025f);
  FillScanInput<13>(R, 6, 0.01f);
  FillScanInput<11>(bias, 5, 0.01f);
  if (check) {
    Ref(B, S, H, Hd, input, R, bias, init, refOut, refFinal);
  }
  if (!RunOnDevice(B, S, H, Heads, Hd, repeats, input, R, bias, init, out, final)) {
    return 1;
  }
  if (!check) {
    return 0;
  }
  const float maxDiff = std::max(MaxAbsDiff(out, refOut), MaxAbsDiff(final, refFinal));
  std::cout << "CHECK B=" << B << " S=" << S << " H=" << H << " max_diff=" << maxDiff << std::endl;
  return maxDiff < 1.0e-2f ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  int64_t B = 1, S = 2, H = 4, Heads = 1;
  int repeats = 0;
  bool check = true;
  if (argc >= 6) {
    B = std::stoll(argv[1]);
    S = std::stoll(argv[2]);
    H = std::stoll(argv[3]);
    Heads = std::stoll(argv[4]);
    repeats = std::stoi(argv[5]);
    check = argc >= 7 ? (std::stoi(argv[6]) != 0) : false;
  }
  if (B <= 0 || S <= 0 || H <= 0 || Heads <= 0) {
    std::cerr << "B, S, H, and Heads must be positive" << std::endl;
    return 1;
  }
  const auto headLayout = std::div(H, Heads);
  if (headLayout.rem != 0) {
    std::cerr << "H must be divisible by Heads" << std::endl;
    return 1;
  }

  ProbeRuntime runtime;
  if (!runtime.Init({"libascend_all_ops.so", "libcust_opmaster_rt2.0.so", "libcust_opapi.so"})) {
    return 1;
  }
  return RunCase(B, S, H, Heads, headLayout.quot, repeats, check);
}
