# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real shared benchmark consumers without datasets or NPU kernels."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

benchmark_common = pytest.importorskip(
    "graph.benchmark_common"
)

COMMON = Path(__file__).resolve().parents[1]
ROOT = COMMON.parent
OPERATORS = {
    "appnp": ("csr_appnp_propagate_fused", "benchmark_pyg_appnp_e2e.py"),
    "sage": ("csr_sage_mean_root_relu_fused", "benchmark_pyg_sage_e2e.py"),
}


def _script(kind):
    operator, filename = OPERATORS[kind]
    return COMMON / operator / "tests" / "model_e2e" / filename


@pytest.mark.parametrize("kind", ("appnp", "sage"))
def test_real_benchmark_help(kind):
    environment = dict(
        os.environ, PYTHONPATH=str(ROOT), TORCH_DEVICE_BACKEND_AUTOLOAD="0"
    )
    result = subprocess.run(
        [sys.executable, str(_script(kind)), "--help"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--dataset-root", "--checkpoint", "--build", "--output", "--repeat"):
        assert option in result.stdout


def test_appnp_cpu_rewrite_matches_pyg():
    from torch_geometric.nn import APPNP

    benchmark = benchmark_common.load_module(
        _script("appnp"), "appnp_binding_regression"
    )
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    layout = benchmark.normalized_csr(edges, 3)
    actual = benchmark.resident_propagate(features, layout, 2, 0.1)
    expected = APPNP(K=2, alpha=0.1)(features, edges)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_sage_cpu_neighbor_aggregation():
    benchmark = benchmark_common.load_module(_script("sage"), "sage_binding_regression")
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    edges = torch.tensor([[0, 1, 1], [1, 0, 2]], dtype=torch.int64)
    layout = benchmark.build_csr(edges, 3)
    actual = benchmark.neighbor_sum(features, layout)
    expected = torch.tensor([[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
