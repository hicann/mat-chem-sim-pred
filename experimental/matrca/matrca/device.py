# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Device selection (Ascend NPU → CUDA → CPU) and device-aware helpers.

``torch_npu`` is optional: when it is missing or no NPU is visible the code
falls back automatically, so the same scripts run on an Ascend server, a GPU
workstation or a laptop.
"""
import importlib
import importlib.util
import os
import warnings

import torch

_VALID = ("auto", "npu", "cuda", "cpu")


def npu_available():
    """Return True when torch_npu is importable and at least one NPU is visible."""
    if importlib.util.find_spec("torch_npu") is None:
        return False
    try:
        importlib.import_module("torch_npu")
        return bool(torch.npu.is_available())
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False


def select_device(preference="auto"):
    """Pick the compute device.

    Args:
        preference: ``auto``, ``npu``, ``cuda`` or ``cpu``. The environment
            variable ``RCA_DEVICE`` overrides ``auto``.

    Returns:
        torch.device. An unavailable accelerator degrades to the next option
        with a warning instead of raising.
    """
    pref = (preference or "auto").lower()
    if pref == "auto":
        pref = os.environ.get("RCA_DEVICE", "auto").lower()
    if pref not in _VALID:
        raise ValueError(f"device must be one of {_VALID}, got {preference!r}")
    if pref in ("auto", "npu"):
        if npu_available():
            return torch.device("npu:0")
        if pref == "npu":
            warnings.warn("NPU requested but torch_npu/NPU is not available; falling back.")
    if pref in ("auto", "npu", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if pref == "cuda":
            warnings.warn("CUDA requested but not available; falling back to CPU.")
    return torch.device("cpu")


def compute_dtype(device):
    """float32 on NPU (float64 support is limited there), float64 elsewhere for statistics."""
    return torch.float32 if device.type == "npu" else torch.float64


def synchronize(device):
    """Block until queued kernels finish, so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "npu":
        torch.npu.synchronize()


def run_with_cpu_fallback(fn, *tensors):
    """Run ``fn`` on the tensors' device; if the op is not implemented there, run it on CPU.

    Used for linear-algebra kernels (``linalg.inv``, ``erfc``) whose
    availability differs between accelerator software stacks.
    """
    try:
        return fn(*tensors)
    except RuntimeError as exc:
        dev = tensors[0].device
        if dev.type == "cpu":
            raise
        warnings.warn(f"{getattr(fn, '__name__', 'op')} not supported on {dev}, using CPU: {exc}")
        out = fn(*[t.cpu() for t in tensors])
        return out.to(dev)
