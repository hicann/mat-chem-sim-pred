#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""End-to-end benchmark for S6 Selective Scan Fused."""

import json
import time

import torch

from s6scan_smoke_common import (
    DEFAULT_DEVICE,
    load_driver,
    log_stdout,
    run_encoder,
    unpack_scan_parameters,
)


def torch_s6(features, weights, biases):
    batch, length, input_size = features.shape
    hidden = weights.shape[1]
    params = unpack_scan_parameters(weights, biases, input_size)

    state = torch.zeros(batch, hidden, device=features.device, dtype=features.dtype)
    outputs = []
    for position in range(length):
        token = features[:, position, :]
        delta = torch.nn.functional.softplus(token @ params.delta_weights + params.delta_bias)
        transition = torch.exp(-delta * params.decay)
        gate = torch.sigmoid(token @ params.gate_weights + params.gate_bias)
        projection = token @ params.projection_weights + params.projection_bias
        state = transition * state + gate * projection
        outputs.append(state.unsqueeze(1))
    return torch.cat(outputs, dim=1)


def mean_latency_ms(call, *, warmup=3, repeats=10):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    started = time.time()
    for _ in range(repeats):
        call()
    torch.npu.synchronize()
    return (time.time() - started) / repeats * 1000


def main():
    driver = load_driver()
    batch, length, input_size, hidden, layers = 32, 336, 11, 64, 3
    log_stdout(f"[shape] B={batch} L={length} enc_in={input_size} H={hidden} layers={layers}")
    torch.manual_seed(42)
    weights = [
        torch.randn(size * 3, hidden, device=DEFAULT_DEVICE) * 0.01 for size in (input_size, hidden, hidden)
    ]
    biases = [
        torch.cat(
            [
                torch.randn(3 * hidden, device=DEFAULT_DEVICE) * 0.01,
                torch.rand(hidden, device=DEFAULT_DEVICE) * 0.5 + 0.1,
            ]
        )
        for _ in range(layers)
    ]
    features = torch.randn(batch, length, input_size, device=DEFAULT_DEVICE) * 0.1
    fused = features
    reference = features
    for weight, bias in zip(weights, biases):
        fused = driver(fused, weight, bias)
        reference = torch_s6(reference, weight, bias)
    max_diff = (fused - reference).abs().max().item()
    log_stdout(f"[correct] fused-encoder vs fp32-torch  max_diff={max_diff:.3e}")

    torch.npu.synchronize()
    fused_ms = mean_latency_ms(lambda: driver(features, weights[0], biases[0]))
    torch_ms = mean_latency_ms(lambda: torch_s6(features, weights[0], biases[0]))
    e2e_fused = mean_latency_ms(lambda: run_encoder(driver, features, weights, biases))
    e2e_torch = mean_latency_ms(lambda: run_encoder(torch_s6, features, weights, biases))
    result = {
        "correctness_max_diff": max_diff,
        "component_torch_ms": round(torch_ms, 2),
        "component_fused_ms": round(fused_ms, 2),
        "component_speedup": round(torch_ms / fused_ms, 2),
        "e2e_torch_ms": round(e2e_torch, 2),
        "e2e_fused_ms": round(e2e_fused, 2),
        "e2e_speedup": round(e2e_torch / e2e_fused, 2),
    }
    log_stdout(f"[RESULT] {json.dumps(result)}")


if __name__ == "__main__":
    main()
