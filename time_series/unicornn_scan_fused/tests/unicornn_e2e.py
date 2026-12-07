#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the UnICORNN oscillator with UnicornnScanFused and PyTorch.

The [IN+2, H] projection holds IN input projection rows, a diagonal
recurrent weight row, and a control row. The bias has shape [H].
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = (
    "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_unicornn_scan_fused/build_out"
)
OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnUnicornnScanFused", 4)


def custom_unicornn(x, packed_weights, packed_bias):
    """Run UnicornnScanFused over the input sequence."""
    return recurrent_e2e.run_scan(
        OPERATOR, x, packed_weights, packed_bias, packed_weights.shape[1]
    )


DT, ALPHA = 0.042, 1.0


def torch_unicornn_loop(x, packed_weights, packed_bias, hidden_size):
    """Faithful UnICORNN per-timestep loop (framework baseline). x[B,L,IN] -> out[B,L,H].

    Wcat[IN+2,H]: rows[0:IN]=V, row[IN]=w (diag recurrent), row[IN+1]=c (control). bcat[H]=b.
    """
    batch_size, seq_len, input_size = x.shape
    weight_in = packed_weights[0:input_size, :]
    w = packed_weights[input_size, :]
    c = packed_weights[input_size + 1, :]
    sigc = torch.sigmoid(c)
    y = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    z = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    outs = []
    for s in range(seq_len):
        xs = x[:, s, :]
        arg = w * y + xs @ weight_in + packed_bias
        z = z - DT * sigc * (torch.tanh(arg) + ALPHA * y)
        y = y + DT * sigc * z
        outs.append(y)
    return torch.stack(outs, dim=1)


def make_params(input_size, hidden_size, scale):
    """Generate packed weights and bias for one benchmark layer."""
    weights = (
        (torch.rand(input_size + 2, hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1)
        * scale
    ).contiguous()
    bias = (
        (torch.rand(hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1) * scale
    ).contiguous()
    return weights, bias


def main():
    """Compare the PyTorch and fused Unicornn encoders."""
    recurrent_e2e.benchmark_encoder(
        sys.argv[1:],
        torch_unicornn_loop,
        custom_unicornn,
        make_params,
        "/home/ql2025/work/tslib_cann_ops_dev/docs/unicornn_scan_fused_e2e_results.json",
    )


if __name__ == "__main__":
    main()
