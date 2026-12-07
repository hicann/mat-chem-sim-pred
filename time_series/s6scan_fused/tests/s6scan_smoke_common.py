# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the generated S6Scan ACLNN entry point in both validation scripts."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from time_series.common import recurrent_e2e


DEFAULT_DEVICE = recurrent_e2e.DEVICE
DEFAULT_BUILD = Path("/home/ql2025/work/tslib_cann_ops_dev/build/msopgen_s6scan_fused/build_out")
run_encoder = recurrent_e2e.run_encoder
log_stdout = recurrent_e2e.log_stdout


class ScanParameters(NamedTuple):
    """Packed projection weights and recurrent parameters."""

    delta_weights: np.ndarray | torch.Tensor
    gate_weights: np.ndarray | torch.Tensor
    projection_weights: np.ndarray | torch.Tensor
    delta_bias: np.ndarray | torch.Tensor
    gate_bias: np.ndarray | torch.Tensor
    projection_bias: np.ndarray | torch.Tensor
    decay: np.ndarray | torch.Tensor


def unpack_scan_parameters(weights, biases, input_size):
    """Use the same packed parameter order in the NumPy and Torch references."""
    hidden = weights.shape[1]
    gate_end = 2 * input_size
    gate_bias_end = 2 * hidden
    projection_bias_end = 3 * hidden
    decay_end = 4 * hidden
    return ScanParameters(
        delta_weights=weights[:input_size, :],
        gate_weights=weights[input_size:gate_end, :],
        projection_weights=weights[gate_end:, :],
        delta_bias=biases[:hidden],
        gate_bias=biases[hidden:gate_bias_end],
        projection_bias=biases[gate_bias_end:projection_bias_end],
        decay=biases[projection_bias_end:decay_end],
    )


def run_s6scan(operator, features, weights, biases):
    return recurrent_e2e.run_scan(operator, features, weights, biases, weights.shape[1])


def load_driver():
    operator = recurrent_e2e.FusedScan(DEFAULT_BUILD, "aclnnS6scanFused", 4)
    return partial(run_s6scan, operator)
