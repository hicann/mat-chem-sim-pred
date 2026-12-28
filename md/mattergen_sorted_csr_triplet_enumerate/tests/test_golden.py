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
    "sorted_golden", Path(__file__).with_name("golden.py")
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)


class SortedCsrTripletEnumerateGoldenTest(unittest.TestCase):
    def test_exact_stored_order(self):
        got = G.sorted_triplets_golden([2, 0, 1, 3], [0, 3, 4], [0, 0, 0, 1])
        self.assertEqual(
            got, ([2, 1, 2, 0, 0, 1], [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1])
        )
        self.assertEqual(
            got[0][:2], [2, 1], "must not sort [2,0,1] into canonical order"
        )

    def test_empty_minimum_capacity(self):
        self.assertEqual(G.sorted_triplets_golden([], [0], []), ([], [], []))
        G.ensure_capacity(0, 0)
        with self.assertRaises(G.CapacityError):
            G.ensure_capacity(6, 5)

    def test_malformed_inputs(self):
        for args in (
            ([0], [0, 2], [0]),
            ([0], [0, 1], [1]),
            ([1], [0, 1], [0]),
            ([0], [], [0]),
        ):
            with self.assertRaises(ValueError):
                G.sorted_triplets_golden(*args)
        with self.assertRaises(TypeError):
            G.sorted_triplets_golden([0.0], [0, 1], [0])

    def test_random_repeated(self):
        rng = random.Random(9191)
        for trial in range(150):
            q_count, rows = trial % 33, 1 + trial % 5
            shuffled, rowptr, query = G.make_sorted_case(q_count, rows, rng)
            first = G.sorted_triplets_golden(shuffled, rowptr, query)
            self.assertEqual(first, G.sorted_triplets_golden(shuffled, rowptr, query))
            G.ensure_capacity(len(first[0]), len(first[0]))
            if first[0]:
                with self.assertRaises(G.CapacityError):
                    G.ensure_capacity(len(first[0]), len(first[0]) - 1)


if __name__ == "__main__":
    unittest.main()
