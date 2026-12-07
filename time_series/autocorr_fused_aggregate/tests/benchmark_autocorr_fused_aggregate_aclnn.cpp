/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "autocorr_probe.h"

namespace {

using namespace autocorr_probe;

double NowMs() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

double Mean(const std::vector<double>& values) {
  return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

float FastExpRef(float x) {
  float y = 1.0f + x / 32.0f;
  for (int i = 0; i < 5; ++i) {
    y *= y;
  }
  return y;
}

void FillInput(std::vector<float>& query, std::vector<float>& key, std::vector<float>& value) {
  for (size_t i = 0; i < query.size(); ++i) {
    const int32_t q = static_cast<int32_t>((i * 37U + 11U) % 101U) - 50;
    query[i] = static_cast<float>(q) / 50.0f;
    key[i] = query[i];
    const int32_t v = static_cast<int32_t>((i * 17U + 5U) % 97U) - 48;
    value[i] = static_cast<float>(v) / 23.0f;
  }
}

void NormalizeScores(std::vector<float>& scores, int64_t top_k) {
  float max_value = scores[0];
  for (int64_t k = 1; k < top_k; ++k) {
    max_value = std::max(max_value, scores[static_cast<size_t>(k)]);
  }
  float sum = 0.0f;
  for (int64_t k = 0; k < top_k; ++k) {
    const float e = FastExpRef(scores[static_cast<size_t>(k)] - max_value);
    scores[static_cast<size_t>(k)] = e;
    sum += e;
  }
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int64_t k = 0; k < top_k; ++k) {
    scores[static_cast<size_t>(k)] *= inv;
  }
}

void CpuFusedTopK(
    const std::vector<float>& query,
    const std::vector<float>& key,
    const std::vector<float>& value,
    std::vector<float>& output,
    int64_t batch,
    int64_t heads,
    int64_t embed,
    int64_t length,
    int64_t top_k) {
  const int64_t groups = batch * heads * embed;
  for (int64_t group = 0; group < groups; ++group) {
    const int64_t base = group * length;
    std::vector<float> scores(static_cast<size_t>(top_k), -1.0e30f);
    std::vector<int32_t> lags(static_cast<size_t>(top_k), -1);
    for (int64_t lag = 0; lag < length; ++lag) {
      float score = 0.0f;
      const int64_t no_wrap = length - lag;
      for (int64_t t = 0; t < no_wrap; ++t) {
        score += query[static_cast<size_t>(base + t)] *
                 key[static_cast<size_t>(base + t + lag)];
      }
      for (int64_t t = no_wrap; t < length; ++t) {
        score += query[static_cast<size_t>(base + t)] *
                 key[static_cast<size_t>(base + t - no_wrap)];
      }
      if (score <= scores[static_cast<size_t>(top_k - 1)]) {
        continue;
      }
      int64_t pos = top_k - 1;
      while (pos > 0 && score > scores[static_cast<size_t>(pos - 1)]) {
        scores[static_cast<size_t>(pos)] = scores[static_cast<size_t>(pos - 1)];
        lags[static_cast<size_t>(pos)] = lags[static_cast<size_t>(pos - 1)];
        --pos;
      }
      scores[static_cast<size_t>(pos)] = score;
      lags[static_cast<size_t>(pos)] = static_cast<int32_t>(lag);
    }

    NormalizeScores(scores, top_k);

    for (int64_t t = 0; t < length; ++t) {
      float acc = 0.0f;
      for (int64_t k = 0; k < top_k; ++k) {
        int64_t src_t = t + lags[static_cast<size_t>(k)];
        if (src_t >= length) {
          src_t -= length;
        }
        acc += scores[static_cast<size_t>(k)] * value[static_cast<size_t>(base + src_t)];
      }
      output[static_cast<size_t>(base + t)] = acc;
    }
  }
}

bool CollectSamples(const AutoCorrTensors& tensors, aclrtStream stream, int64_t topK, int warmup,
                    double& coldMs, std::vector<double>& hotMs)
{
  if (!tensors.Run(topK, stream, &coldMs)) {
    return false;
  }
  for (int i = 0; i < warmup; ++i) {
    if (!tensors.Run(topK, stream)) {
      return false;
    }
  }
  for (double& elapsed : hotMs) {
    if (!tensors.Run(topK, stream, &elapsed)) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv)
{
  int64_t batch = argc > 1 ? std::stoll(argv[1]) : 8;
  int64_t heads = argc > 2 ? std::stoll(argv[2]) : 4;
  int64_t embed = argc > 3 ? std::stoll(argv[3]) : 32;
  int64_t length = argc > 4 ? std::stoll(argv[4]) : 96;
  int64_t top_k = argc > 5 ? std::stoll(argv[5]) : 1;
  int warmup = argc > 6 ? std::stoi(argv[6]) : 3;
  int repeat = argc > 7 ? std::stoi(argv[7]) : 10;
  if (std::min({batch, heads, embed, length, top_k}) <= 0 || top_k > length || warmup < 0 || repeat <= 0) {
    std::cerr << "Invalid shape, top_k, warmup, or repeat" << std::endl;
    return 1;
  }
  const int64_t total = batch * heads * embed * length;
  std::vector<float> h_query(static_cast<size_t>(total));
  std::vector<float> h_key(static_cast<size_t>(total));
  std::vector<float> h_value(static_cast<size_t>(total));
  std::vector<float> h_output(static_cast<size_t>(total), 0.0f);
  std::vector<float> h_expected(static_cast<size_t>(total), 0.0f);
  FillInput(h_query, h_key, h_value);

  const double cpu_start = NowMs();
  CpuFusedTopK(h_query, h_key, h_value, h_expected, batch, heads, embed, length, top_k);
  const double cpu_ms = NowMs() - cpu_start;

  ProbeRuntime runtime;
  ProbeStream stream;
  AutoCorrTensors tensors;
  if (!runtime.Init({"libascend_all_ops.so", "libcust_opapi.so"}, true) || !stream.Init() ||
      !tensors.Init({batch, heads, embed, length}, h_query, h_key, h_value)) {
    return 1;
  }

  double cold_ms = 0.0;
  std::vector<double> hot_ms(static_cast<size_t>(repeat));
  if (!CollectSamples(tensors, stream.Get(), top_k, warmup, cold_ms, hot_ms) || !tensors.CopyOutput(h_output)) {
    return 1;
  }
  const float max_abs_diff = MaxAbsDiff(h_output, h_expected);
  const double npu_hot = Mean(hot_ms);
  const double speedup = npu_hot > 0.0 ? cpu_ms / npu_hot : 0.0;
  std::cout << "name,shape,cpu_ref_ms,npu_cold_ms,npu_hot_ms,max_abs_diff,npu_hot_vs_cpu\n";
  std::cout << "AutoCorrFusedAggregate,"
            << batch << "x" << heads << "x" << embed << "x" << length << "xK" << top_k << ","
            << cpu_ms << "," << cold_ms << "," << npu_hot << "," << max_abs_diff << ","
            << speedup << "\n";

  return max_abs_diff <= 1e-4f ? 0 : 2;
}
