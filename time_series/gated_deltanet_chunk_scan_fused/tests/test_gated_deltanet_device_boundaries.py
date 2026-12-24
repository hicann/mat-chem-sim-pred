# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Real-device Ascend NPU boundary tests for GatedDeltanetChunkScanFused."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gated_deltanet_chunk_scan_reference = _load_module(
    "gated_deltanet_ref_dev", ROOT / "reference" / "reference.py"
).gated_deltanet_chunk_scan_reference
DirectGatedDeltanetChunkScan = _load_module(
    "gated_deltanet_val_dev", ROOT / "tests" / "validate_benchmark.py"
).DirectGatedDeltanetChunkScan


def _get_operator() -> DirectGatedDeltanetChunkScan:
    build_dir = Path(
        os.environ.get("GATED_DELTANET_BUILD_DIR", str(ROOT / "build"))
    )
    host = build_dir / "libgated_deltanet_chunk_scan_host.so"
    if not host.is_file() and not (build_dir / "lib" / host.name).is_file():
        pytest.skip("Device build artifacts not found")
    return DirectGatedDeltanetChunkScan(build_dir)


@pytest.mark.parametrize(
    "b,h,l,d",
    [
        (1, 1, 1, 8),
        (2, 3, 17, 16),
        (3, 4, 32, 24),
        (5, 7, 33, 32),
        (9, 8, 64, 48),
        (4, 16, 129, 64),
    ],
)
def test_device_matches_cpu_reference_across_boundaries(
    b: int, h: int, l: int, d: int  # noqa: E741
):
    op = _get_operator()
    rng = np.random.default_rng(5000 + b * 29 + h * 13 + l * 3 + d)
    scale = 1.0 / np.sqrt(float(d))
    q_np = (rng.standard_normal((b, h, l, d)) * scale).astype(np.float32)
    k_np = (rng.standard_normal((b, h, l, d)) * scale).astype(np.float32)
    v_np = rng.uniform(-1.0, 1.0, size=(b, h, l, d)).astype(np.float32)
    a_np = rng.uniform(0.8, 1.0, size=(b, h, l)).astype(np.float32)
    b_np = rng.uniform(0.0, 1.5, size=(b, h, l)).astype(np.float32)
    s_np = (rng.standard_normal((b, h, d, d)) * 0.1).astype(np.float32)

    ref_out, ref_s = gated_deltanet_chunk_scan_reference(
        q_np, k_np, v_np, a_np, b_np, s_np
    )
    device = torch.device("npu:0")
    npu_in = [torch.from_numpy(x).to(device) for x in (q_np, k_np, v_np, a_np, b_np, s_np)]
    act_out, act_s = op(*npu_in)
    torch.npu.synchronize()

    np.testing.assert_allclose(act_out.cpu().numpy(), ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(act_s.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)
