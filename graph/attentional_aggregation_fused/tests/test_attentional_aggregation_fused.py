# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import importlib.util
from pathlib import Path

import numpy as np


def reference():
    spec = importlib.util.spec_from_file_location(
        "attention_reference", Path(__file__).parents[1] / "reference" / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_graph_attention_and_singleton():
    graph_ptr = np.array([0, 2, 3], np.int32)
    features = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    gates = np.array([0, np.log(2.0), -3], np.float32)
    expected = np.array([[7 / 3, 10 / 3], [5, 6]], np.float32)
    np.testing.assert_allclose(
        reference().attentional_aggregation(graph_ptr, features, gates), expected
    )


def test_more_graphs_than_nodes_preserves_empty_rows():
    features = np.array([[1, -2], [3, 4]], np.float32)
    gates = np.array([2, -3], np.float32)
    aggregate = reference().attentional_aggregation
    pooled = aggregate(np.array([0, 1, 1, 2], np.int32), features, gates)
    np.testing.assert_array_equal(pooled, [[1, -2], [0, 0], [3, 4]])
    padded = aggregate(np.array([0, 0, 1, 1, 1, 2, 2], np.int32), features, gates)
    np.testing.assert_array_equal(padded, [[0, 0], [1, -2], [0, 0], [0, 0], [3, 4], [0, 0]])


def test_random_segments_match_independent_stable_softmax():
    generator = np.random.default_rng(20260801)
    graph_ptr = np.array([0, 4, 11, 13], np.int32)
    features = generator.normal(size=(13, 16)).astype(np.float32)
    gates = generator.normal(size=13).astype(np.float32)
    expected = np.empty((3, 16), np.float32)
    for graph in range(3):
        begin, end = graph_ptr[graph], graph_ptr[graph + 1]
        maximum = max(float(gates[node]) for node in range(begin, end))
        denominator = sum(
            np.exp(float(gates[node]) - maximum) for node in range(begin, end)
        )
        for channel in range(16):
            expected[graph, channel] = sum(
                np.exp(float(gates[node]) - maximum)
                / denominator
                * features[node, channel]
                for node in range(begin, end)
            )
    np.testing.assert_allclose(
        reference().attentional_aggregation(graph_ptr, features, gates),
        expected,
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_equal_gates_reduce_to_mean():
    graph_ptr = np.array([0, 3], np.int32)
    features = np.array([[1, 2], [4, 8], [-2, 5]], np.float32)
    gates = np.zeros(3, np.float32)
    np.testing.assert_allclose(
        reference().attentional_aggregation(graph_ptr, features, gates),
        features.mean(axis=0, keepdims=True),
    )


def test_dispatch_contract():
    dispatch = reference().use_custom_path
    assert dispatch(96, 4, 32, np.float32)
    assert not dispatch(96, 3, 32, np.float32)
    assert not dispatch(96, 4, 1025, np.float32)
    assert not dispatch(96, 4, 32, np.float16)
    assert not dispatch(96, 4, 32, np.float32, False)


def test_host_api_contains_attention_contract():
    source = (
        Path(__file__).parents[1] / "op_host" / "attentional_aggregation_fused_host.h"
    ).read_text()
    assert "aclnnAttentionalAggregationFused" in source
    assert "gates" in source


def _kernel_reference(graph_ptr, features, gates, initial_max):
    """Mirror the kernel max-subtraction path with a configurable initial max."""
    output = np.empty((graph_ptr.size - 1, features.shape[1]), dtype=np.float32)
    for graph in range(graph_ptr.size - 1):
        begin, end = int(graph_ptr[graph]), int(graph_ptr[graph + 1])
        maximum = np.float32(initial_max)
        for node in range(begin, end):
            maximum = max(maximum, gates[node])
        denominator = np.float32(0.0)
        for node in range(begin, end):
            denominator = np.float32(
                denominator + np.exp(np.float32(gates[node] - maximum))
            )
        for channel in range(features.shape[1]):
            accumulator = np.float32(0.0)
            for node in range(begin, end):
                coefficient = np.float32(
                    np.exp(np.float32(gates[node] - maximum)) / denominator
                )
                accumulator = np.float32(
                    accumulator + coefficient * features[node, channel]
                )
            output[graph, channel] = accumulator
    return output


def test_minimum_finite_gates_do_not_produce_nan():
    """每个图的门全为最小有限 FP32 时输出必须是有限加权平均。

    kernel 用十进制字面量 -3.402823e38 初始化最大值，该值略大于 -FLT_MAX，
    于是所有 gate - maximum 都小到 exp 下溢为 0，分母为 0 产生 0/0 = NaN。
    以 -FLT_MAX 初始化即可修复该边界。
    """
    graph_ptr = np.array([0, 2, 3], np.int32)
    features = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    lowest = np.float32(np.finfo(np.float32).min)
    gates = np.full(3, lowest, np.float32)

    # 触发缺陷的字面量确实大于 -FLT_MAX
    assert np.float32(-3.402823e38) > lowest

    fixed = _kernel_reference(graph_ptr, features, gates, lowest)
    assert np.isfinite(fixed).all()
    np.testing.assert_allclose(
        fixed, reference().attentional_aggregation(graph_ptr, features, gates)
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        buggy = _kernel_reference(graph_ptr, features, gates, np.float32(-3.402823e38))
    assert np.isnan(buggy).all()
