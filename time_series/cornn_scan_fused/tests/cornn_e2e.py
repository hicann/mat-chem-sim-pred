#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the coRNN IMEX recurrence with CornnScanFused and PyTorch.

The packed projection has shape [2H+IN, H] and acts on [y; z; x_s].
The bias has shape [H].
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_cornn_scan_fused/build_out"
OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnCornnScanFused", 4)


def custom_cornn(x, packed_weights, packed_bias):
    """Run CornnScanFused over the input sequence."""
    return recurrent_e2e.run_scan(
        OPERATOR, x, packed_weights, packed_bias, packed_weights.shape[1]
    )


DT, GAMMA, EPS = 0.042, 1.0, 1.0


def torch_cornn_loop(x, packed_weights, packed_bias, hidden_size):
    """Faithful coRNN IMEX per-timestep loop (framework baseline). x[B,L,IN] -> out[B,L,H].

    Wcat[2H+IN,H]: rows[0:H]=Wy, rows[H:2H]=Wz, rows[2H:2H+IN]=V. bcat[H].
    """
    batch_size, seq_len, _ = x.shape
    y = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    z = torch.zeros(batch_size, hidden_size, device=recurrent_e2e.DEVICE)
    outs = []
    for s in range(seq_len):
        xs = x[:, s, :]
        zc = torch.cat([y, z, xs], dim=-1)
        pre = zc @ packed_weights + packed_bias
        z = z + DT * (torch.tanh(pre) - GAMMA * y - EPS * z)
        y = y + DT * z
        outs.append(y)
    return torch.stack(outs, dim=1)


def make_params(input_size, hidden_size, scale):
    """Generate packed weights and bias for one benchmark layer."""
    weights = (
        (
            torch.rand(
                2 * hidden_size + input_size, hidden_size, device=recurrent_e2e.DEVICE
            )
            * 2
            - 1
        )
        * scale
    ).contiguous()
    bias = (
        (torch.rand(hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1) * scale
    ).contiguous()
    return weights, bias


def main():
    """Compare the PyTorch and fused Cornn encoders."""
    recurrent_e2e.benchmark_encoder(
        sys.argv[1:],
        torch_cornn_loop,
        custom_cornn,
        make_params,
        "/home/ql2025/work/tslib_cann_ops_dev/docs/cornn_scan_fused_e2e_results.json",
    )


if __name__ == "__main__":
    main()
