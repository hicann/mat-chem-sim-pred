#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Correctness probe for S6 Selective Scan Fused."""

import numpy as np
import torch

from s6scan_smoke_common import (
    DEFAULT_DEVICE,
    load_driver,
    log_stdout,
    unpack_scan_parameters,
)


def cpu_s6(features, weights, biases):
    batch, length, input_size = features.shape
    hidden = weights.shape[1]
    params = unpack_scan_parameters(weights, biases, input_size)
    outputs = np.zeros((batch, length, hidden), dtype=np.float32)
    for row, sequence in zip(outputs, features):
        state = np.zeros(hidden, dtype=np.float32)
        for index, token in enumerate(sequence):
            delta = np.log(1.0 + np.exp(token @ params.delta_weights + params.delta_bias))
            transition = np.exp(-delta * params.decay)
            gate = 1.0 / (1.0 + np.exp(-(token @ params.gate_weights + params.gate_bias)))
            projection = token @ params.projection_weights + params.projection_bias
            state = transition * state + gate * projection
            row[index] = state
    return outputs


def main():
    driver = load_driver()
    shapes = [(4, 7, 16, 16), (8, 33, 21, 32), (16, 64, 11, 64), (8, 50, 64, 64)]
    np.random.seed(42)
    for batch, length, input_size, hidden in shapes:
        features = (
            ((np.arange(batch * length * input_size) % 17 - 8) * 0.003)
            .astype(np.float32)
            .reshape(batch, length, input_size)
        )
        weights = (
            ((np.arange(input_size * 3 * hidden) % 13 - 6) * 0.001)
            .astype(np.float32)
            .reshape(input_size * 3, hidden)
        )
        biases = ((np.arange(4 * hidden) % 11 - 5) * 0.001).astype(np.float32)
        decay_start = 3 * hidden
        biases[decay_start:] = np.abs(biases[decay_start:]) + 0.1

        reference = cpu_s6(features, weights, biases)
        tensors = (torch.from_numpy(value).to(DEFAULT_DEVICE) for value in (features, weights, biases))
        output = driver(*tensors).cpu().numpy()
        max_diff = np.abs(reference - output).max()
        log_stdout(f"CHECK B={batch} L={length} IN={input_size} H={hidden} max_diff={max_diff:.6e}")


if __name__ == "__main__":
    main()
