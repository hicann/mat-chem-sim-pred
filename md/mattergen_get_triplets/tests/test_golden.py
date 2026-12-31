#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import importlib.util
import random
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

SPEC = importlib.util.spec_from_file_location(
    "get_golden", Path(__file__).with_name("golden.py")
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)


class GetTripletsGoldenTest(unittest.TestCase):
    def test_original_edge_order(self):
        got = G.triplets_golden([[0, 1, 0, 1], [0, 0, 0, 1]], 2)
        self.assertEqual(
            got, ([1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1])
        )
        self.assertEqual(
            got[0][:2],
            [1, 2],
            "stable CSR must retain input edge order within each target",
        )
        # This order is intentional; downstream floating reduction bit-exactness is not part of the contract.

    def test_empty_minimum_capacity(self):
        self.assertEqual(G.triplets_golden([[], []], 1), ([], [], []))
        G.ensure_capacity(0, 0)
        with self.assertRaises(G.CapacityError):
            G.ensure_capacity(6, 5)
        with self.assertRaises(ValueError):
            G.ensure_capacity(0, -1)

    def test_bad_shape_dtype_and_indices(self):
        with self.assertRaises(ValueError):
            G.triplets_golden([[0], [1, 2]], 2)
        with self.assertRaises(ValueError):
            G.triplets_golden([[0], [2]], 2)
        with self.assertRaises(ValueError):
            G.triplets_golden([[0.0], [1.0]], 2)
        with self.assertRaises(ValueError):
            G.triplets_golden([[], []], 0)

    def test_random_repeated(self):
        rng = random.Random(8181)
        for trial in range(150):
            atoms, e_count = 1 + trial % 9, trial % 37
            edge = [[rng.randrange(atoms) for _ in range(e_count)] for _ in range(2)]
            first = G.triplets_golden(edge, atoms)
            self.assertEqual(first, G.triplets_golden(edge, atoms))
            G.ensure_capacity(len(first[0]), len(first[0]))
            if first[0]:
                with self.assertRaises(G.CapacityError):
                    G.ensure_capacity(len(first[0]), len(first[0]) - 1)


if __name__ == "__main__":
    unittest.main()
