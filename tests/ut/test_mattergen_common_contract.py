# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Source contracts for MatterGen common review fixes; no CANN runtime required."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_smoke_raii_handles_are_not_copyable():
    text = (ROOT / "md/common/mattergen_acl_smoke_utils.h").read_text()
    for name in ("AclContext", "DeviceBuffer", "TensorHandle", "ExecutorHandle"):
        assert f"{name}() = default;" in text
        assert f"{name}(const {name}&) = delete;" in text
        assert f"{name}& operator=(const {name}&) = delete;" in text


def test_smoke_verify_and_zero_upload_reject_invalid_memory_access():
    text = (ROOT / "md/common/mattergen_acl_smoke_utils.h").read_text()
    assert "const size_t commonSize = std::min(actual.size(), expected.size());" in text
    assert "actual.size() - commonSize" in text
    assert "expected.size() - commonSize" in text
    assert "if (paddedElements == 0) return true;" in text


def test_zero_length_tensor_and_duplicate_self_contracts():
    aclnn = (ROOT / "md/common/mattergen_graph_aclnn_utils.h").read_text()
    assert "length < 0 || (length > 0 && data == nullptr)" in aclnn
    kernel = (ROOT / "md/common/mattergen_graph_kernel_impl.h").read_text()
    assert "selfCount += sortedValue[i] == q ? 1 : 0;" in kernel
    assert "total += end - begin - selfCount;" in kernel


def test_torch_extension_probes_and_arch_are_validated():
    text = (ROOT / "cmake/MattergenTorchExtension.cmake").read_text()
    for result in ("TORCH_ROOT_RESULT", "TORCH_CXX11_ABI_RESULT", "TORCH_NPU_RESULT"):
        assert result in text
    assert 'TORCH_CXX11_ABI MATCHES "^[01]$"' in text
    assert 'set(MATTERGEN_NPU_ARCH "dav-2201" CACHE STRING' in text
    assert "--npu-arch=${MATTERGEN_NPU_ARCH}" in text


def test_graph_gm_index_math_uses_64_bit():
    text = (ROOT / "md/common/mattergen_graph_kernel_impl.h").read_text()
    for forbidden in ("3U * edge", "3U * k", "edgeIndex[numEdges + edge]", "edgeIndex[numEdges + k]"):
        assert forbidden not in text
    assert "3ULL * static_cast<uint64_t>(edge)" in text
    assert "static_cast<uint64_t>(numEdges)" in text
