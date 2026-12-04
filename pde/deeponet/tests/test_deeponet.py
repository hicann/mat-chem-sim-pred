#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


def deeponet_numpy(
    branch_input,
    trunk_input,
    branch_weights_list,
    branch_bias_list,
    trunk_weights_list,
    trunk_bias_list,
):
    def fc_forward(x, weights_list, bias_list):
        h = x
        for weight, b in zip(weights_list, bias_list):
            h = np.tanh(h @ weight.T + b)
        return h

    branch_code = fc_forward(branch_input, branch_weights_list, branch_bias_list)
    trunk_code = fc_forward(trunk_input, trunk_weights_list, trunk_bias_list)

    result = branch_code @ trunk_code.T
    return result


class TestDeepOnet:
    @staticmethod
    def test_single_query():
        np.random.seed(42)
        batch = 2
        branch_dim = 10
        trunk_dim = 2
        latent_dim = 8
        query = 5

        branch_in = np.random.randn(batch, branch_dim).astype(np.float32)
        trunk_in = np.random.randn(query, trunk_dim).astype(np.float32)

        branch_weight = np.random.randn(latent_dim, branch_dim).astype(np.float32)
        bb = np.random.randn(latent_dim).astype(np.float32)
        trunk_weight = np.random.randn(latent_dim, trunk_dim).astype(np.float32)
        bt = np.random.randn(latent_dim).astype(np.float32)

        result = deeponet_numpy(
            branch_in, trunk_in, [branch_weight], [bb], [trunk_weight], [bt]
        )
        assert result.shape == (batch, query)
        assert np.all(np.isfinite(result))

    @staticmethod
    def test_single_layer():
        np.random.seed(0)
        branch_in = np.random.randn(1, 5).astype(np.float32)
        trunk_in = np.random.randn(3, 2).astype(np.float32)

        branch_weight = np.random.randn(4, 5).astype(np.float32)
        bb = np.random.randn(4).astype(np.float32)
        trunk_weight = np.random.randn(4, 2).astype(np.float32)
        bt = np.random.randn(4).astype(np.float32)

        result = deeponet_numpy(
            branch_in, trunk_in, [branch_weight], [bb], [trunk_weight], [bt]
        )
        assert result.shape == (1, 3)

    @staticmethod
    def test_same_input_output():
        np.random.seed(0)
        branch_in = np.ones((1, 3), dtype=np.float32)
        trunk_in = np.ones((2, 2), dtype=np.float32)

        branch_weight = np.zeros((4, 3), dtype=np.float32)
        bb = np.zeros(4, dtype=np.float32)
        trunk_weight = np.zeros((4, 2), dtype=np.float32)
        bt = np.zeros(4, dtype=np.float32)

        result = deeponet_numpy(
            branch_in, trunk_in, [branch_weight], [bb], [trunk_weight], [bt]
        )
        assert np.allclose(result, 0, atol=1e-6)
