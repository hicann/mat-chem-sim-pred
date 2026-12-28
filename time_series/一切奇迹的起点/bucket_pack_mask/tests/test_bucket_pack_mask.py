# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import numpy as np


BP_CASES = [
    {
        "id": "01",
        "dtype": "float32",
        "B": 4,
        "C": 1,
        "lens": [3, 0, 8, 5],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "arange",
        "seed": 0,
    },
    {
        "id": "02",
        "dtype": "float32",
        "B": 2,
        "C": 2,
        "lens": [4, 8],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "arange",
        "seed": 1,
    },
    {
        "id": "03",
        "dtype": "float32",
        "B": 3,
        "C": 2,
        "lens": [5, 0, 7],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 2,
    },
    {
        "id": "04",
        "dtype": "float32",
        "B": 3,
        "C": 1,
        "lens": [0, 0, 0],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 3,
    },
    {
        "id": "05",
        "dtype": "float32",
        "B": 4,
        "C": 1,
        "lens": [3, 1, 5, 2],
        "boundaries": [8],
        "pad_value": 0.0,
        "seq": "arange",
        "seed": 4,
    },
    {
        "id": "06",
        "dtype": "float32",
        "B": 3,
        "C": 3,
        "lens": [2, 3, 1],
        "boundaries": [8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 5,
    },
    {
        "id": "07",
        "dtype": "float32",
        "B": 3,
        "C": 2,
        "lens": [8, 8, 8],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 6,
    },
    {
        "id": "08",
        "dtype": "float32",
        "B": 3,
        "C": 1,
        "lens": [3, 6, 8],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 7,
    },
    {
        "id": "09",
        "dtype": "float32",
        "B": 6,
        "C": 17,
        "lens": [5, 9, 2, 7, 3, 6],
        "boundaries": [4, 8, 16],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 8,
    },
    {
        "id": "10",
        "dtype": "float16",
        "B": 4,
        "C": 3,
        "lens": [3, 7, 1, 5],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 9,
    },
    {
        "id": "11",
        "dtype": "float32",
        "B": 6,
        "C": 2,
        "lens": [2, 2, 2, 2, 2, 2],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "seed": 10,
    },
    {
        "id": "12",
        "dtype": "float32",
        "B": 2,
        "C": 2,
        "lens": [3, 5],
        "boundaries": [4, 8],
        "pad_value": -1.5,
        "seq": "random",
        "seed": 11,
    },
    {
        "id": "13",
        "dtype": "float32",
        "B": 3,
        "C": 2,
        "lens": [4, 3, 5],
        "boundaries": [4, 8],
        "pad_value": 0.0,
        "seq": "random",
        "inject_nan": 3,
        "seed": 12,
    },
    {
        "id": "15",
        "dtype": "float32",
        "B": 5,
        "C": 1,
        "lens": [8, 0, 40, 0, 2],
        "boundaries": [8, 16, 32],
        "pad_value": 0.0,
        "seq": "arange",
        "seed": 14,
    },
]


def bp_reference(seqs, offsets, boundaries, pad_value=0.0):
    batch = len(offsets) - 1
    lens = [int(offsets[b + 1] - offsets[b]) for b in range(batch)]
    num_bounds = len(boundaries)
    group_raw = []
    for lb in lens:
        if lb == 0:
            group_raw.append(-1)
            continue
        found = -1
        for k in range(num_bounds):
            if lb <= boundaries[k]:
                found = k
                break
        group_raw.append(found)
    used = sorted({x for x in group_raw if x >= 0})
    remap = {k: i for (i, k) in enumerate(used)}
    ng = len(used)
    caps = [0] * ng
    for b in range(batch):
        if group_raw[b] >= 0:
            caps[remap[group_raw[b]]] += lens[b]
    cap = max(caps) if caps else 0
    cols = seqs.shape[1] if seqs.ndim == 2 else 0
    packed = np.full((ng, cap, cols), pad_value, dtype=seqs.dtype)
    mask = np.zeros((ng, cap), dtype=np.int8)
    inverse = np.full((batch,), -1, dtype=np.int32)
    cursor = [0] * ng
    for b in range(batch):
        if group_raw[b] < 0:
            continue
        gi = remap[group_raw[b]]
        r0 = cursor[gi]
        n = lens[b]
        if n > 0:
            packed[gi, r0:r0 + n, :] = seqs[offsets[b]:offsets[b] + n, :]
            mask[gi, r0:r0 + n] = 1
        inverse[b] = gi * cap + r0
        cursor[gi] = r0 + n
    return packed, mask, inverse, np.array(caps, dtype=np.int32)


def bp_build_inputs(case):
    dt = np.dtype(case["dtype"])
    rng = np.random.default_rng(case["seed"])
    cols = int(case["C"])
    lens = [int(v) for v in case["lens"]]
    total_rows = int(sum(lens))
    offsets = np.concatenate(([0], np.cumsum(lens))).astype(np.int32)
    if total_rows == 0:
        seqs = np.zeros((0, cols), dtype=dt)
    elif case["seq"] == "arange":
        seqs = np.arange(total_rows * cols, dtype=dt).reshape(total_rows, cols)
    else:
        seqs = rng.standard_normal((total_rows, cols), dtype=np.float32).astype(dt)
    for _ in range(int(case.get("inject_nan", 0))):
        r = int(rng.integers(0, total_rows))
        c = int(rng.integers(0, cols))
        seqs[r, c] = np.nan
    return seqs, offsets


def bp_assert_invariants(seqs, offsets, boundaries, pad_value, packed, mask, inverse, caps):
    batch = len(offsets) - 1
    cols = seqs.shape[1]
    ng = int(caps.shape[0])
    cap = int(caps.max()) if ng > 0 else 0
    assert packed.shape == (ng, cap, cols)
    assert packed.dtype == seqs.dtype
    assert mask.shape == (ng, cap)
    assert mask.dtype == np.int8
    assert inverse.shape == (batch,)
    assert inverse.dtype == np.int32
    assert caps.dtype == np.int32

    max_bound = boundaries[-1]
    for b in range(batch):
        r0 = int(offsets[b])
        n = int(offsets[b + 1]) - r0
        if n == 0 or n > max_bound:
            assert int(inverse[b]) == -1
            continue
        flat = int(inverse[b])
        assert flat >= 0
        gi = flat // cap
        pos = flat % cap
        assert np.all(mask[gi, pos:pos + n] == 1)
        np.testing.assert_array_equal(packed[gi, pos:pos + n, :], seqs[r0:r0 + n, :])

    pad_scalar = np.array(pad_value, dtype=seqs.dtype)
    for gi in range(ng):
        used = int(caps[gi])
        assert np.all(mask[gi, :used] == 1)
        assert np.all(mask[gi, used:] == 0)
        if used < cap:
            np.testing.assert_array_equal(packed[gi, used:, :], pad_scalar)


def test_all_reference_cases():
    for case in BP_CASES:
        seqs, offsets = bp_build_inputs(case)
        packed, mask, inverse, caps = bp_reference(
            seqs, offsets, case["boundaries"], case["pad_value"]
        )
        bp_assert_invariants(
            seqs, offsets, case["boundaries"], case["pad_value"],
            packed, mask, inverse, caps,
        )


def test_case01_exact_values():
    case = BP_CASES[0]
    seqs, offsets = bp_build_inputs(case)
    packed, mask, inverse, caps = bp_reference(
        seqs, offsets, case["boundaries"], case["pad_value"]
    )
    assert caps.tolist() == [3, 13]
    assert inverse.tolist() == [0, -1, 13, 21]
    assert mask[0].tolist() == [1] * 3 + [0] * 10
    assert mask[1].tolist() == [1] * 13
    assert packed[0, :3, 0].tolist() == [0.0, 1.0, 2.0]
    assert packed[1, :13, 0].tolist() == [float(i) for i in range(3, 16)]


def test_drop_and_empty_buckets():
    case = BP_CASES[-1]
    seqs, offsets = bp_build_inputs(case)
    packed, mask, inverse, caps = bp_reference(
        seqs, offsets, case["boundaries"], case["pad_value"]
    )
    assert caps.tolist() == [10]
    assert inverse.tolist() == [0, -1, -1, -1, 8]
    assert mask.shape == (1, 10)
    assert np.all(mask == 1)
    assert packed[0, :8, 0].tolist() == [float(i) for i in range(8)]
    assert packed[0, 8:10, 0].tolist() == [48.0, 49.0]


def test_quad_four_buckets():
    lens = [1, 3, 5, 7, 2, 4, 6, 8]
    offsets = np.concatenate(([0], np.cumsum(lens))).astype(np.int32)
    seqs = np.arange(sum(lens) * 4, dtype=np.float32).reshape(sum(lens), 4)
    boundaries = [2, 4, 6, 8]
    packed, mask, inverse, caps = bp_reference(seqs, offsets, boundaries, -2.25)
    assert caps.tolist() == [3, 7, 11, 15]
    assert packed.shape == (4, 15, 4)
    bp_assert_invariants(seqs, offsets, boundaries, -2.25, packed, mask, inverse, caps)


def test_scaled_stream_stress():
    rng = np.random.default_rng(13)
    batch = 128
    cols = 16
    const_len = 16
    lens = [const_len] * batch
    offsets = np.concatenate(([0], np.cumsum(lens))).astype(np.int32)
    seqs = rng.standard_normal((batch * const_len, cols), dtype=np.float32)
    boundaries = [32, 128, 256]
    packed, mask, inverse, caps = bp_reference(seqs, offsets, boundaries, 0.0)
    assert packed.shape == (1, batch * const_len, cols)
    assert caps.tolist() == [batch * const_len]
    bp_assert_invariants(seqs, offsets, boundaries, 0.0, packed, mask, inverse, caps)


def test_all_dropped_over_bound():
    seqs = np.arange(20, dtype=np.float32).reshape(10, 2)
    offsets = np.array([0, 5, 10], dtype=np.int32)
    packed, mask, inverse, caps = bp_reference(seqs, offsets, [2, 4], 0.0)
    assert packed.shape == (0, 0, 2)
    assert mask.shape == (0, 0)
    assert inverse.tolist() == [-1, -1]
    assert caps.shape == (0,)


if __name__ == "__main__":
    test_all_reference_cases()
    test_case01_exact_values()
    test_drop_and_empty_buckets()
    test_quad_four_buckets()
    test_scaled_stream_stress()
    test_all_dropped_over_bound()
