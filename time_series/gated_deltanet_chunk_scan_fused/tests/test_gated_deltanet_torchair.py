# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TorchAir custom_op & FakeTensor meta-inference tests for GatedDeltanetChunkScanFused."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torchair_adapter as _ADAPTER  # noqa: E402
from reference import reference as _REF  # noqa: E402


def test_adapter_declares_custom_op_fake_and_ge_converter():
    source = (ROOT / "torchair_adapter.py").read_text(encoding="utf-8")
    assert 'custom_op("matchem::gated_deltanet_scan", mutates_args=())' in source
    assert "@gated_deltanet_scan.register_fake" in source
    assert "register_fx_node_ge_converter" in source
    assert callable(_ADAPTER.has_compiled_npu_kernel)
    assert callable(_ADAPTER.register_torchair_ge_converter)


def test_custom_op_eager_meta_and_fullgraph_compile():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    b, h, l, d = 2, 2, 16, 16  # noqa: E741
    q_np = (rng.standard_normal((b, h, l, d)) * 0.25).astype(np.float32)
    k_np = (rng.standard_normal((b, h, l, d)) * 0.25).astype(np.float32)
    v_np = rng.uniform(-1.0, 1.0, size=(b, h, l, d)).astype(np.float32)
    a_np = rng.uniform(0.8, 0.99, size=(b, h, l)).astype(np.float32)
    b_np = rng.uniform(0.1, 1.1, size=(b, h, l)).astype(np.float32)
    s_np = (rng.standard_normal((b, h, d, d)) * 0.1).astype(np.float32)

    ref_out, ref_s = _REF.gated_deltanet_chunk_scan_reference(
        q_np, k_np, v_np, a_np, b_np, s_np
    )
    tensors = [torch.from_numpy(x) for x in (q_np, k_np, v_np, a_np, b_np, s_np)]
    out, final_s = torch.ops.matchem.gated_deltanet_scan(*tensors)
    np.testing.assert_allclose(out.numpy(), ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(final_s.numpy(), ref_s, rtol=1e-5, atol=1e-5)

    meta_in = [t.to("meta") for t in tensors]
    meta_out, meta_s = torch.ops.matchem.gated_deltanet_scan(*meta_in)
    assert meta_out.device.type == "meta" and meta_out.shape == (b, h, l, d)
    assert meta_s.device.type == "meta" and meta_s.shape == (b, h, d, d)

    compiled = torch.compile(
        lambda *xs: torch.ops.matchem.gated_deltanet_scan(*xs),
        backend="eager",
        fullgraph=True,
    )
    c_out, c_s = compiled(*tensors)
    np.testing.assert_allclose(c_out.numpy(), ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c_s.numpy(), ref_s, rtol=1e-5, atol=1e-5)
