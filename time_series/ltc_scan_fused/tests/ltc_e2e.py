#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the LTC ODE solver with LtcScanFused and PyTorch.

The [H+IN, H] projection stores the recurrent and input weights by row.
The bias tensor packs [b, gleak, Eleak, cm, A] in five groups of H.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_ltc_scan_fused/build_out"
OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnLtcScanFused", 4)


def custom_ltc(x, packed_weights, packed_bias):
    """Run LtcScanFused over the input sequence."""
    return recurrent_e2e.run_scan(
        OPERATOR, x, packed_weights, packed_bias, packed_weights.shape[1]
    )


DT = 0.042
K_UNFOLD = 6


def torch_ltc_loop(x, packed_weights, packed_bias, hidden_size):
    """Faithful LTC fused-ODE-solver per-timestep loop (framework baseline). x[B,L,IN] -> out[B,L,H].

    Wcat[H+IN,H]: rows[0:H]=W_rec, rows[H:H+IN]=W_in. bcat[5H]=[b|gleak|Eleak|cm|A].
    """
    batch_size, seq_len, input_size = x.shape
    input_end = hidden_size + input_size
    potential_start = 2 * hidden_size
    capacitance_start = 3 * hidden_size
    reversal_start = 4 * hidden_size
    bias_end = 5 * hidden_size
    weight_rec = packed_weights[0:hidden_size, :]
    weight_in = packed_weights[hidden_size:input_end, :]
    b = packed_bias[0:hidden_size]
    gleak = packed_bias[hidden_size:potential_start]
    leak_potential = packed_bias[potential_start:capacitance_start]
    cm = packed_bias[capacitance_start:reversal_start]
    reversal_potential = packed_bias[reversal_start:bias_end]
    cm_dt = cm / DT
    h = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    outs = []
    for s in range(seq_len):
        wx = x[:, s, :] @ weight_in
        for _ in range(K_UNFOLD):
            f = torch.sigmoid(h @ weight_rec + wx + b)
            h = (cm_dt * h + gleak * leak_potential + f * reversal_potential) / (
                cm_dt + gleak + f
            )
        outs.append(h)
    return torch.stack(outs, dim=1)


def make_params(input_size, hidden_size, scale):
    """Generate packed weights and bias for one benchmark layer."""
    weights = (
        (
            torch.rand(
                hidden_size + input_size, hidden_size, device=recurrent_e2e.DEVICE
            )
            * 2
            - 1
        )
        * scale
    ).contiguous()
    bias = (torch.rand(hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1) * scale
    gleak = torch.rand(hidden_size, device=recurrent_e2e.DEVICE) + 0.5
    leak_potential = (
        torch.rand(hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1
    ) * 0.1
    cm = torch.rand(hidden_size, device=recurrent_e2e.DEVICE) + 0.5
    reversal_potential = (
        torch.rand(hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1
    ) * 0.5
    bias = torch.cat(
        [bias, gleak, leak_potential, cm, reversal_potential], dim=0
    ).contiguous()
    return weights, bias


def main():
    """Compare the PyTorch and fused Ltc encoders."""
    recurrent_e2e.benchmark_encoder(
        sys.argv[1:],
        torch_ltc_loop,
        custom_ltc,
        make_params,
        "/home/ql2025/work/tslib_cann_ops_dev/docs/ltc_scan_fused_e2e_results.json",
    )


if __name__ == "__main__":
    main()
