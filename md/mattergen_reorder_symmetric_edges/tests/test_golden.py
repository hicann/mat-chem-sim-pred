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
import struct
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

SPEC = importlib.util.spec_from_file_location(
    "reorder_golden", Path(__file__).with_name("golden.py")
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)


def packed(rows):
    return b"".join(
        struct.pack("!f", float(x))
        for row in rows
        for x in (row if isinstance(row, list) else [row])
    )


def small():
    edge = [[0, 1, 2, 2, 3, 1], [1, 0, 2, 2, 1, 3]]
    cell = [[1, 2, 3], [4, 5, 6], [-1, 0, 2], [1, 0, 0], [7, 8, 9], [0, 0, -2]]
    dist = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    vector = [[i + 0.125 for i in range(3 * e, 3 * e + 3)] for e in range(6)]
    return edge, cell, [4, 2], dist, vector


class ReorderGoldenTest(unittest.TestCase):
    def test_deterministic_bit_exact(self):
        args = small()
        got = G.reorder_golden(*args)
        self.assertEqual(got[0], [[0, 2, 1, 2, 1, 3], [1, 2, 0, 2, 3, 1]])
        self.assertEqual(got[2], [4, 2])
        self.assertEqual(got[3], [0.25, 0.75, 0.25, 0.75, 1.5, 1.5])
        order = [0, 2, 0, 2, 5, 5]
        signs = [1.0, 1.0, -1.0, -1.0, 1.0, -1.0]
        for output_index, values in ((1, args[1]), (4, args[4])):
            expected = [[sign * x for x in values[e]] for sign, e in zip(signs, order)]
            self.assertEqual(packed(got[output_index]), packed(expected))
        self.assertEqual(G.reorder_golden(*args), got)

    def test_empty_minimum_and_capacity(self):
        empty = G.reorder_golden([[], []], [], [0], [], [])
        self.assertEqual(empty, ([[], []], [], [0], [], []))
        G.ensure_capacity(0, 0)
        with self.assertRaises(G.CapacityError) as ctx:
            G.ensure_capacity(6, 5)
        self.assertEqual((ctx.exception.required, ctx.exception.capacity), (6, 5))

    def test_validation(self):
        args = list(small())
        args[2] = [3, 1]
        with self.assertRaises(ValueError):
            G.reorder_golden(*args)
        with self.assertRaises(ValueError):
            G.reorder_golden([[0], [1, 2]], [[0, 0, 0]], [1], [1], [[0, 0, 0]])
        with self.assertRaises(TypeError):
            G.reorder_golden([[0.0], [1.0]], [[0, 0, 0]], [1], [1], [[0, 0, 0]])

    def test_random_and_repeated(self):
        rng = random.Random(7123)
        for trial in range(100):
            e_count, images = trial % 31, 1 + trial % 4
            edge = [[rng.randrange(7) for _ in range(e_count)] for _ in range(2)]
            cell = [[rng.randrange(-1, 2) for _ in range(3)] for _ in range(e_count)]
            dist = [rng.random() for _ in range(e_count)]
            vector = [[rng.uniform(-10, 10) for _ in range(3)] for _ in range(e_count)]
            neighbors = [0] * images
            for _ in range(e_count):
                neighbors[rng.randrange(images)] += 1
            args = edge, cell, neighbors, dist, vector
            first = G.reorder_golden(*args)
            self.assertEqual(first, G.reorder_golden(*args))
            G.ensure_capacity(len(first[3]), len(first[3]))
            if first[3]:
                with self.assertRaises(G.CapacityError):
                    G.ensure_capacity(len(first[3]), len(first[3]) - 1)


if __name__ == "__main__":
    unittest.main()
