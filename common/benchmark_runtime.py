# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared timing, output, and training helpers for operator model benchmarks."""

import argparse
import hashlib
import importlib.util
import json
import logging
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import median


def model_benchmark_parser() -> argparse.ArgumentParser:
    """Create a parser with the common model-benchmark output and timing flags."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    return parser


def load_benchmark_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_benchmark_json(path: Path, payload, *, trailing_newline: bool = False) -> None:
    text = json.dumps(payload, indent=2)
    if trailing_newline:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def configure_benchmark_logger(logger: logging.Logger) -> None:
    if logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_benchmark_json(logger: logging.Logger, value, *, indent=None) -> None:
    configure_benchmark_logger(logger)
    logger.info(json.dumps(value, indent=indent))


def measure_npu_samples(
    call: Callable,
    warmup: int,
    repeat: int,
    synchronize: Callable[[], None],
    *,
    sync_each_warmup: bool = True,
):
    """Measure completed calls while retaining the driver's original warmup barriers."""
    output = None
    for _ in range(warmup):
        output = call()
        if sync_each_warmup:
            synchronize()
    if not sync_each_warmup:
        synchronize()

    samples_ms = []
    for _ in range(repeat):
        synchronize()
        start = time.perf_counter()
        output = call()
        synchronize()
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return samples_ms, output


def measure_cpu(call: Callable, warmup: int, repeat: int):
    import torch

    output = None
    samples_ms = []
    with torch.no_grad():
        for _ in range(warmup):
            output = call()
        for _ in range(repeat):
            start = time.perf_counter()
            output = call()
            samples_ms.append((time.perf_counter() - start) * 1000.0)
    return float(median(samples_ms)), output, samples_ms


def measure_npu(call: Callable, warmup: int, repeat: int):
    import torch
    import torch_npu

    with torch.no_grad():
        samples_ms, output = measure_npu_samples(
            call, warmup, repeat, torch_npu.npu.synchronize
        )
    return float(median(samples_ms)), output, samples_ms


def benchmark_cpu_threads(
    call: Callable, thread_counts: Iterable[int], warmup: int, repeat: int
):
    import torch

    results = []
    outputs = {}
    for threads in thread_counts:
        torch.set_num_threads(threads)
        median_ms, output, samples_ms = measure_cpu(call, warmup, repeat)
        results.append({"threads": threads, "median_ms": median_ms, "samples_ms": samples_ms})
        outputs[threads] = output
    best = min(results, key=lambda row: row["median_ms"])
    return results, best, outputs.get(best["threads"])


def train_graph_epoch(model, optimizer, data) -> None:
    from torch.nn import functional

    model.train()
    optimizer.zero_grad()
    logits = model(data.x, data.edge_index)
    loss = functional.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
