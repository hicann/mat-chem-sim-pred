# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run and compare torch and ACLNN recurrent operators in the E2E benchmarks."""

import ctypes
import glob
import importlib
import json
import time
from ctypes import POINTER, byref, c_int, c_int64, c_uint64, c_void_p
from pathlib import Path
from statistics import median

import torch

from common.benchmark_runtime import write_benchmark_json

DEVICE = "npu:0"
ACL_FLOAT = 0
ACL_FORMAT_ND = 2
NNOPBASE = "/usr/local/Ascend/ascend-toolkit/latest/lib64/libnnopbase.so"


def configure_tensor_descriptors(acl):
    """Declare the common ACL tensor creation and destruction signatures."""
    acl.aclCreateTensor.argtypes = [
        POINTER(c_int64),
        c_uint64,
        c_int,
        POINTER(c_int64),
        c_int64,
        c_int,
        POINTER(c_int64),
        c_uint64,
        c_void_p,
    ]
    acl.aclCreateTensor.restype = c_void_p
    acl.aclDestroyTensor.argtypes = [c_void_p]
    acl.aclDestroyTensor.restype = c_int


def create_tensor_descriptor(acl, tensor):
    """Describe a contiguous FP32 tensor using canonical row-major strides."""
    dims = list(tensor.shape)
    strides = []
    stride = 1
    for dim in reversed(dims):
        strides.insert(0, stride)
        stride *= dim
    shape_array = (c_int64 * len(dims))(*dims)
    stride_array = (c_int64 * len(strides))(*strides)
    desc = acl.aclCreateTensor(
        shape_array,
        len(dims),
        ACL_FLOAT,
        stride_array,
        0,
        ACL_FORMAT_ND,
        shape_array,
        len(dims),
        c_void_p(tensor.data_ptr()),
    )
    if not desc:
        raise RuntimeError("aclCreateTensor failed")
    return desc


class FusedScan:
    """Load one generated ACLNN binding and manage its tensor descriptors."""

    def __init__(self, build_dir, symbol, tensor_count):
        importlib.import_module("torch_npu")
        torch.empty(1, device=DEVICE)
        torch.npu.synchronize()

        kernel = next(glob.iglob(f"{build_dir}/**/libascend_all_ops.so", recursive=True), None)
        if kernel is not None:
            ctypes.CDLL(kernel, mode=ctypes.RTLD_GLOBAL)
        self.acl = ctypes.CDLL(NNOPBASE, mode=ctypes.RTLD_GLOBAL)
        library = ctypes.CDLL(f"{build_dir}/op_api/lib/libcust_opapi.so", mode=ctypes.RTLD_GLOBAL)
        configure_tensor_descriptors(self.acl)

        self.symbol = symbol
        self.query = getattr(library, f"{symbol}GetWorkspaceSize")
        self.query.argtypes = [c_void_p] * tensor_count + [
            POINTER(c_uint64),
            POINTER(c_void_p),
        ]
        self.query.restype = c_int
        self.launch = getattr(library, symbol)
        self.launch.argtypes = [c_void_p, c_uint64, c_void_p, c_void_p]
        self.launch.restype = c_int

    def run(self, *tensors):
        """Launch the operator with contiguous inputs and preallocated outputs."""
        descriptors = []
        cleanup_status = 0
        try:
            for tensor in tensors:
                descriptors.append(create_tensor_descriptor(self.acl, tensor))
            workspace_size = c_uint64()
            executor = c_void_p()
            status = self.query(*descriptors, byref(workspace_size), byref(executor))
            if status:
                raise RuntimeError(f"GetWorkspaceSize ret={status}")

            workspace = None
            if workspace_size.value:
                workspace = torch.empty((workspace_size.value,), dtype=torch.uint8, device=DEVICE)
            workspace_ptr = c_void_p(0 if workspace is None else workspace.data_ptr())
            stream = c_void_p(torch.npu.current_stream().npu_stream)
            status = self.launch(workspace_ptr, workspace_size.value, executor, stream)
            if status:
                raise RuntimeError(f"{self.symbol} ret={status}")
            torch.npu.synchronize()
        finally:
            for desc in descriptors:
                status = self.acl.aclDestroyTensor(desc)
                cleanup_status = cleanup_status or status
        if cleanup_status:
            raise RuntimeError(f"aclDestroyTensor ret={cleanup_status}")


def run_scan(operator, x, weights, bias, hidden_size):
    """Apply a scan whose ACLNN signature takes three input tensors and one output."""
    x = x.contiguous()
    weights = weights.contiguous()
    bias = bias.contiguous()
    batch_size, seq_len, _ = x.shape
    out = torch.zeros(batch_size, seq_len, hidden_size, device=DEVICE)
    operator.run(x, weights, bias, out)
    return out


def run_encoder(scan, inputs, weights, biases):
    """Use each recurrent layer's output as the next layer's input."""
    for index, weight in enumerate(weights):
        inputs = scan(inputs, weight, biases[index])
    return inputs


def bench(fn, warmup=3, repeat=20):
    """Time individual completed calls after a single warmup barrier."""
    samples = []
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        for _ in range(repeat):
            start = time.perf_counter()
            fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
    return float(median(samples)) if samples else float("nan")


def log_stdout(message):
    """Write and flush a plain benchmark message to the current stdout."""
    import logging
    import sys

    from common.benchmark_runtime import configure_benchmark_logger

    logger = logging.getLogger(f"{__name__}.stdout")
    configure_benchmark_logger(logger)
    logger.handlers[0].stream = sys.stdout
    logger.info("%s", message)


def report_result(result, output_path=None):
    """Print the E2E result and optionally write its JSON artifact."""
    log_stdout("[RESULT] " + json.dumps(result))
    if output_path is not None:
        write_benchmark_json(Path(output_path), result)


def _time_encoder(reference_step, fused_scan, inputs, weights, biases):
    component_torch_ms = bench(
        lambda: reference_step(inputs, weights[0], biases[0]), warmup=2, repeat=10
    )
    component_fused_ms = bench(
        lambda: fused_scan(inputs, weights[0], biases[0]), warmup=3, repeat=20
    )
    e2e_torch_ms = bench(
        lambda: run_encoder(reference_step, inputs, weights, biases),
        warmup=2,
        repeat=6,
    )
    e2e_fused_ms = bench(
        lambda: run_encoder(fused_scan, inputs, weights, biases),
        warmup=3,
        repeat=12,
    )
    return {
        "component_torch_ms": component_torch_ms,
        "component_fused_ms": component_fused_ms,
        "component_speedup": component_torch_ms / component_fused_ms,
        "e2e_torch_ms": e2e_torch_ms,
        "e2e_fused_ms": e2e_fused_ms,
        "e2e_speedup": e2e_torch_ms / e2e_fused_ms,
    }


def _compare_encoder(reference_step, fused_scan, inputs, weights, biases):
    layer_input = inputs
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        expected = reference_step(layer_input, weight, bias)
        actual = fused_scan(layer_input, weight, bias)
        diff = (actual - expected).abs().max().item()
        rel = diff / (expected.abs().max().item() + 1e-9)
        log_stdout(
            f"[layer{index}] op vs torch-loop  max_diff={diff:.3e}  rel={rel:.3e}"
        )
        layer_input = expected

    reference = run_encoder(reference_step, inputs, weights, biases)
    fused = run_encoder(fused_scan, inputs, weights, biases)
    diff = (fused - reference).abs().max().item()
    rel = diff / (reference.abs().max().item() + 1e-9)
    log_stdout(
        f"[correct] fused-encoder vs fp32-torch  max_diff={diff:.3e}  rel={rel:.3e}"
    )
    timings = _time_encoder(reference_step, fused_scan, inputs, weights, biases)
    return diff, rel, timings


def benchmark_encoder(args, reference_scan, fused_scan, make_params, output_path=None):
    """Compare recurrent layers and their full stack using the positional benchmark CLI."""
    defaults = (32, 336, 11, 64, 3)
    batch_size, seq_len, enc_in, hidden_size, layers = (
        int(args[index]) if index < len(args) else default for index, default in enumerate(defaults)
    )
    torch.manual_seed(0)
    log_stdout(
        f"[shape] B={batch_size} L={seq_len} enc_in={enc_in} H={hidden_size} layers={layers}"
    )

    series = torch.randn(batch_size, seq_len, enc_in, device=DEVICE)
    inputs = (
        (series - series.mean(dim=1, keepdim=True)) / (series.std(dim=1, keepdim=True) + 1e-6)
    ).contiguous()
    scale = 1.0 / (hidden_size**0.5)
    weights, biases = [], []
    for index in range(layers):
        input_size = enc_in if index == 0 else hidden_size
        weight, bias = make_params(input_size, hidden_size, scale)
        weights.append(weight)
        biases.append(bias)

    def reference_step(x, weight, bias):
        return reference_scan(x, weight, bias, hidden_size)

    with torch.no_grad():
        diff, rel, timings = _compare_encoder(
            reference_step, fused_scan, inputs, weights, biases
        )

    result = {
        "shape": {
            "B": batch_size,
            "L": seq_len,
            "enc_in": enc_in,
            "H": hidden_size,
            "layers": layers,
        },
        "correctness_max_diff": diff,
        "correctness_rel": rel,
        **timings,
    }
    report_result(result, output_path)
