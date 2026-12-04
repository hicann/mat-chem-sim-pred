#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import time

import numpy as np

from pinn_reference import pinn_fc_numpy


def run_benchmark(batch_sizes=None, hidden_dims=None):
    if batch_sizes is None:
        batch_sizes = [16, 64, 256, 1024, 4096]
    if hidden_dims is None:
        hidden_dims = [64, 128, 256]

    print(f"{'Batch':>8} {'Hidden':>8} {'Time(ms)':>10} {'Pts/s':>12}")
    print("-" * 42)

    for batch_size in batch_sizes:
        for hidden_dim in hidden_dims:
            np.random.seed(0)
            inputs = np.random.randn(batch_size, 3).astype(np.float32)
            w1 = np.random.randn(hidden_dim, 3).astype(np.float32)
            b1 = np.random.randn(hidden_dim).astype(np.float32)
            w2 = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
            b2 = np.random.randn(hidden_dim).astype(np.float32)
            w3 = np.random.randn(1, hidden_dim).astype(np.float32)
            b3 = np.random.randn(1).astype(np.float32)

            start = time.perf_counter()
            for _ in range(100):
                _ = pinn_fc_numpy(inputs, [w1, w2, w3], [b1, b2, b3], "tanh")
            elapsed = (time.perf_counter() - start) / 100

            print(
                f"{batch_size:>8} {hidden_dim:>8} {elapsed * 1000:>10.3f} {batch_size / elapsed:>12.0f}"
            )


if __name__ == "__main__":
    run_benchmark()
