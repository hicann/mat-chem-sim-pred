# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from typing import NamedTuple

import numpy as np
from reference import is_supported, reference


class HypergraphInputs(NamedTuple):
    edge_row_ptr: np.ndarray
    node_index: np.ndarray
    edge_scale: np.ndarray
    node_row_ptr: np.ndarray
    edge_index: np.ndarray
    incidence_position: np.ndarray
    node_scale: np.ndarray
    features: np.ndarray
    attention_logits: np.ndarray


def inputs():
    return HypergraphInputs(
        np.array([0, 2, 4], np.int32),
        np.array([0, 1, 1, 2], np.int32),
        np.array([0.5, 0.5], np.float32),
        np.array([0, 1, 3, 4], np.int32),
        np.array([0, 0, 1, 1], np.int32),
        np.array([0, 1, 2, 3], np.int32),
        np.array([1.0, 0.5, 1.0], np.float32),
        np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 10,
        np.array([[0.1, 0.2], [0.4, -0.2], [0.3, 0.1], [-0.1, 0.5]], np.float32),
    )


def test_csr_limits_in_both_directions():
    for size in (512, 513):
        ptr = np.array([0, size], np.int32)
        offsets = np.arange(size + 1, dtype=np.int32)
        ids = np.arange(size, dtype=np.int32)
        zeros = np.zeros(size, np.int32)
        single = np.ones(1, np.float32)
        scales = np.ones(size, np.float32)
        logits = np.zeros((size, 1), np.float32)
        one_edge = (ptr, ids, single, offsets, zeros, ids, scales, scales[:, None, None], logits)
        one_node = (offsets, zeros, scales, ptr, ids, ids, single, single[:, None, None], logits)
        assert is_supported(*one_edge) == (size <= 512)
        assert is_supported(*one_node) == (size <= 512)


def test_attention_reused_across_both_propagation_stages():
    actual = reference(*inputs())
    assert actual.shape == (3, 2, 2)
    assert np.all(np.isfinite(actual))
    assert not np.allclose(actual[0], actual[2])


def test_dispatch_guard_rejects_mapping_and_training():
    assert not is_supported(*inputs(), requires_grad=True)
    values = list(inputs())
    values[5] = np.array([0, 1, 2, 4], np.int32)
    assert not is_supported(*values)


def test_single_edge_matches_closed_form():
    result = reference(
        np.array([0, 2], np.int32),
        np.array([0, 1], np.int32),
        np.array([2.0], np.float32),
        np.array([0, 1, 2], np.int32),
        np.array([0, 0], np.int32),
        np.array([0, 1], np.int32),
        np.array([4.0, 1.0], np.float32),
        np.array([[[2.0]], [[6.0]]], np.float32),
        np.log(np.array([[1.0], [3.0]], np.float32)),
    )
    np.testing.assert_allclose(result.ravel(), [10.0, 7.5], rtol=1e-6)
