/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../tests/autocorr_probe.h"

int main()
{
  using namespace autocorr_probe;
  ProbeRuntime runtime;
  ProbeStream stream;
  if (!runtime.Init({"libascend_all_ops.so", "libcust_opapi.so"}, true) || !stream.Init()) {
    return 1;
  }

  const std::vector<float> h_query{1.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> h_key{1.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> h_value{10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<float> h_expected{10.0f, 20.0f, 30.0f, 40.0f};
  std::vector<float> h_output(4, 0.0f);

  AutoCorrTensors tensors;
  if (!tensors.Init({1, 1, 1, 4}, h_query, h_key, h_value) ||
      !tensors.Run(1, stream.Get()) || !tensors.CopyOutput(h_output)) {
    return 1;
  }

  const float max_abs_diff = MaxAbsDiff(h_output, h_expected);
  std::cout << "output:";
  for (float v : h_output) {
    std::cout << " " << v;
  }
  std::cout << "\nexpected: 10 20 30 40\n";
  std::cout << "max_abs_diff: " << max_abs_diff << "\n";

  return max_abs_diff <= 1e-4f ? 0 : 2;
}
