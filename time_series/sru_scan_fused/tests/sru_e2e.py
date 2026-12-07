#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""SRU encoder E2E: per-timestep loop vs SruScanFused."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


ROOT = "/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_sru_scan_fused/build_out"
OPERATOR = recurrent_e2e.FusedScan(ROOT, "aclnnSruScanFused", 4)


def custom_op(x, w, b):
    """Run SruScanFused over the input sequence."""
    return recurrent_e2e.run_scan(OPERATOR, x, w, b, w.shape[1])


def torch_loop(x, w, b, hidden_size):
    """Run the SRU recurrence in PyTorch."""
    batch_size, seq_len, input_size = x.shape
    reset_weight_start = 2 * input_size
    weight_end = 3 * input_size
    forget_bias_start = 2 * hidden_size
    reset_bias_start = 3 * hidden_size
    bias_end = 4 * hidden_size
    weight_in = w[0:input_size, :]
    weight_forget = w[input_size:reset_weight_start, :]
    weight_reset = w[reset_weight_start:weight_end, :]
    vf = b[0:hidden_size]
    vr = b[hidden_size:forget_bias_start]
    bf = b[forget_bias_start:reset_bias_start]
    br = b[reset_bias_start:bias_end]
    c = torch.zeros(batch_size, hidden_size, device=x.device)
    outs = []
    for s in range(seq_len):
        xs = x[:, s, :]
        xt = xs @ weight_in
        f = torch.sigmoid(xs @ weight_forget + vf * c + bf)
        r = torch.sigmoid(xs @ weight_reset + vr * c + br)
        c = f * c + (1 - f) * xt
        h = r * torch.tanh(c) + (1 - r) * xt
        outs.append(h)
    return torch.stack(outs, dim=1)


def make_params(input_size, hidden_size, scale):
    """Generate packed weights and bias for one benchmark layer."""
    weights = (
        (torch.rand(3 * input_size, hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1)
        * scale
    ).contiguous()
    bias = (
        (torch.rand(4 * hidden_size, device=recurrent_e2e.DEVICE) * 2 - 1) * scale
    ).contiguous()
    return weights, bias


def main():
    """Compare the PyTorch and fused Sru encoders."""
    recurrent_e2e.benchmark_encoder(sys.argv[1:], torch_loop, custom_op, make_params)


if __name__ == "__main__":
    main()
