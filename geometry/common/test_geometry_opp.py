# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the ordered public ABI, including the ACLNN/tiling boundary, without CANN."""

import json
import re
from pathlib import Path

import pytest


GEOMETRY = Path(__file__).resolve().parents[1]
SIGNATURES = {
    "FarthestPointSamplingFused": (
        "points:float",
        "sample_indices:int32",
        "sample_count:int",
        "batch pointCount sampleCount",
    ),
    "PointBallQueryFused": (
        "points:float queries:float",
        "indices:int32 counts:int32",
        "sample_count:int radius:float",
        "batch pointCount queryCount sampleCount totalQueries radiusSquared",
    ),
    "PpfPointPairFeaturesFused": (
        "position:float normal:float source_index:int32 target_index:int32",
        "features:float",
        "",
        "nodes edges",
    ),
    "DimeNetTripletAngleFused": (
        "position:float idx_i:int32 idx_j:int32 idx_k:int32",
        "angle:float",
        "",
        "nodes triplets",
    ),
    "DimeNetTripletEnumerateFused": (
        "row_ptr:int32 source_index:int32",
        "idx_i:int32 idx_j:int32 idx_k:int32 idx_kj:int32 idx_ji:int32 counts:int32",
        "capacity:int",
        "nodes edges capacity",
    ),
}


def descriptors(signature, *, attr=False):
    result = []
    for item in signature.split():
        name, dtype = item.split(":")
        desc = {
            "name": name,
            "param_type": "required",
            "type": dtype if attr else [dtype],
        }
        if not attr:
            desc["format"] = ["ND"]
        result.append(desc)
    return result


def assert_op_definition(op, definition, expected):
    assert f"OP_ADD({op})" in definition
    for direction, key in (("Input", "input_desc"), ("Output", "output_desc")):
        args = expected.get(key)
        assert args is not None
        assert re.findall(
            rf'{direction}\("(\w+)"\)\.ParamType\(REQUIRED\)'
            r'\.DataType\(\{ge::DT_(\w+)\}\)\.Format\(\{ge::FORMAT_ND\}\)',
            re.sub(r"\s+", "", definition),
        ) == [(arg["name"], arg["type"][0].upper()) for arg in args]
    assert re.findall(
        r'Attr\("(\w+)"\)\.AttrType\(REQUIRED\)\.(Int|Float)\(\)', definition
    ) == [(arg["name"], arg["type"].title()) for arg in expected.get("attr", [])]


@pytest.mark.parametrize("op", SIGNATURES)
def test_geometry_opp_contract(op):
    inputs, outputs, attrs, fields = SIGNATURES[op]
    stem = re.sub(r"(?<!^)(?=[A-Z])", "_", op).lower()
    name = stem.replace("dime_net", "dimenet")
    root = GEOMETRY / name
    expected = {
        "op": op,
        "language": "cpp",
        "input_desc": descriptors(inputs),
        "output_desc": descriptors(outputs),
    }
    if attrs:
        expected["attr"] = descriptors(attrs, attr=True)
    path = root / "msopgen" / f"{name}_msopgen.json"
    assert list(path.parent.glob("*.json")) == [path]
    assert json.loads(path.read_text(encoding="utf-8")) == [expected]

    definition = (root / "op_host" / f"{name}_def.cpp").read_text(encoding="utf-8")
    host = (root / "opp/op_host" / f"{stem}.cpp").read_text(encoding="utf-8")
    kernel = (root / "opp/op_kernel" / f"{stem}.cpp").read_text(encoding="utf-8")
    smoke = (root / "opp" / f"test_aclnn_{name}.cpp").read_text(encoding="utf-8")
    assert f'#include "aclnn_{stem}.h"' in smoke
    assert '#include "../../../common/inc/opp_smoke.h"' in smoke
    assert "opp_smoke::Run(Test)" in smoke
    assert f"aclnn{op}GetWorkspaceSize(" in smoke
    assert f"s.Execute(aclnn{op}, bytes, executor)" in smoke
    assert smoke.count("s.Expect<") == len(expected["output_desc"])
    assert_op_definition(op, definition, expected)
    assert f"REGISTER_TILING_DATA_CLASS({op}," in host
    assert f'#include "{name}_def.h"' in host
    assert f'#include "{name}_kernel.h"' in kernel
    assert re.findall(r"TILING_DATA_FIELD_DEF\(\w+,\s*(\w+)\)", host) == fields.split()
    assert re.findall(r"data\.set_(\w+)\(", host) == fields.split()
    assert re.findall(r"data\.(\w+)", kernel) == fields.split()

    tensors = [arg["name"] for arg in expected["input_desc"] + expected["output_desc"]]
    signature = re.search(rf"void {stem}\s*\(([^)]*)\)", kernel)
    assert signature is not None
    assert [arg.strip() for arg in signature[1].split(",")] == [
        f"GM_ADDR {arg}" for arg in [*tensors, "workspace", "tiling"]
    ]
    init = re.search(r"op\.Init\(([^)]*)\);", kernel)
    assert init is not None
    assert [arg.strip() for arg in init[1].split(",")] == tensors + [
        f"data.{f}" for f in fields.split()
    ]
