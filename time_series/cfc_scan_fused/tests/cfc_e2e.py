#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the CfC encoder with CfcScanFused and the PyTorch recurrence.

The column-packed projection has shape [H+IN, 3H] and acts on [h; x_s].
The three groups of H columns hold Wf1, Wf2, and the interpolation gate
weights. The bias follows the same order.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_cfc_scan_fused/build_out"
OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnCfcScanFused", 4)


def custom_cfc(x, packed_weights, packed_bias):
    """Run CfcScanFused over the input sequence."""
    return recurrent_e2e.run_scan(
        OPERATOR, x, packed_weights, packed_bias, packed_weights.shape[1] // 3
    )


def torch_cfc_loop(x, packed_weights, packed_bias, hidden_size):
    """Faithful CfC closed-form per-timestep loop (framework baseline). x[B,L,IN] -> out[B,L,H]."""
    batch_size, seq_len, _ = x.shape
    h = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    gate_start = 2 * hidden_size
    gate_end = 3 * hidden_size
    weight_f1 = packed_weights[:, 0:hidden_size]
    weight_f2 = packed_weights[:, hidden_size:gate_start]
    weight_gate = packed_weights[:, gate_start:gate_end]
    bf1 = packed_bias[0:hidden_size]
    bf2 = packed_bias[hidden_size:gate_start]
    bt = packed_bias[gate_start:gate_end]
    outs = []
    for s in range(seq_len):
        xs = x[:, s, :]
        z = torch.cat([h, xs], dim=-1)
        ff1 = torch.tanh(z @ weight_f1 + bf1)
        ff2 = torch.tanh(z @ weight_f2 + bf2)
        g = torch.sigmoid(z @ weight_gate + bt)
        h = ff1 * (1 - g) + ff2 * g
        outs.append(h)
    return torch.stack(outs, dim=1)


def make_params(input_size, hidden_size, scale):
    """Generate packed weights and bias for one benchmark layer."""
    weights = (
        (
            torch.rand(
                hidden_size + input_size, 3 * hidden_size, device=recurrent_e2e.DEVICE
            )
            * 2
            - 1
        )
        * scale
    ).contiguous()
    bias = (
        (torch.rand(3 * hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1) * scale
    ).contiguous()
    return weights, bias


def main():
    """Compare the PyTorch and fused Cfc encoders."""
    recurrent_e2e.benchmark_encoder(
        sys.argv[1:],
        torch_cfc_loop,
        custom_cfc,
        make_params,
        "/home/ql2025/work/tslib_cann_ops_dev/docs/cfc_scan_fused_e2e_results.json",
    )


if __name__ == "__main__":
    main()
