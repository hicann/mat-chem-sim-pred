# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Helpers shared by the graph and geometry binding tests."""

import sys
from math import prod
from pathlib import Path
from statistics import median
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.benchmark_runtime import load_benchmark_module, measure_npu_samples


class DispatchTensor:
    """Minimal tensor metadata for checking dispatch without a PyTorch device."""

    def __init__(self, shape, dtype, device="npu", contiguous=True, offset=0):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        self.requires_grad = False
        self._contiguous = contiguous
        self._offset = offset

    def is_contiguous(self):
        return self._contiguous

    def storage_offset(self):
        return self._offset

    def numel(self):
        return prod(self.shape)


def load_operator_module(operator_dir, name, filename):
    """Load an integration module from its operator directory."""
    return load_benchmark_module(name, operator_dir / "integration" / filename)


def assert_dispatch(dispatch, expected, *args, **kwargs):
    """Check that dispatch runs the expected implementation."""
    result = dispatch(lambda: "custom", lambda: "fallback", *args, **kwargs)
    if result != expected:
        raise AssertionError(f"expected dispatch to select {expected!r}, got {result!r}")


def timed_synchronized(function, synchronize, warmup=10, repeat=50):
    """Return median milliseconds including synchronization after each call."""

    def run():
        # Release the output before the timing harness synchronizes.
        function()

    samples, _ = measure_npu_samples(
        run, warmup, repeat, synchronize, sync_each_warmup=False
    )
    return median(samples)
