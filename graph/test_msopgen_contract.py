# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check graph prototypes against registration and raw-pointer launch contracts without CANN."""

import json
import re
from pathlib import Path

import pytest

GRAPH = Path(__file__).resolve().parent

BASIS_COUNTS = {"CsrChebyshevBasisK3Fused": 3, "CsrTagcnBasisK3Fused": 4}
GAT_MODES = {
    "CsrGatAttentionAggregateFused": "Static",
    "CsrGatv2DynamicAttentionAggregateFused": "Dynamic",
}

# Some direct kernels use different member names for the same 32-bit slots.
DEVICE_NAMES = {
    "node_count": "nodes", "graph_count": "graphs", "channel_count": "channels",
    "edge_count": "edges", "head_count": "heads", "core_count": "coreNum",
    "max_segment_size": "maxSegmentSize", "top_k": "topK",
}


def device_layout(root, kernel):
    """Read the exact struct used by the OPP entry's raw tiling cast."""
    (cast,) = re.findall(r"reinterpret_cast<const __gm__ ([\w:]+)\*>\(tiling\)", kernel)
    shared = {
        "SpectralBasis::Tiling": GRAPH / "spectral_basis_kernel_common.h",
        "AttentionFusedTiling": GRAPH / "attention_fused_tiling.h",
    }
    path = shared.get(cast, root / f"op_kernel/{root.name}_kernel.cpp")
    source = path.read_text(encoding="utf-8")
    struct = cast.split("::")[-1]
    (body,) = re.findall(rf"struct\s+{struct}\s*\{{([^{{}}]+)\}};", source)
    fields = []
    for decl in re.sub(r"//[^\n]*", "", body).split(";"):
        decl = decl.strip()
        if not decl or decl.startswith("static constexpr "):
            continue
        dtype, names = decl.split(maxsplit=1)
        # Every supported member is a single naturally aligned four-byte word.
        assert dtype in {"float", "uint32_t"}, (path, decl)
        for name in names.split(","):
            name = name.strip()
            array = re.fullmatch(r"reserved\[(\d+)\]", name)
            if array:
                fields.extend((dtype, f"reserved{i}") for i in range(int(array[1])))
            else:
                fields.append((dtype, DEVICE_NAMES.get(name, name)))
    return fields


def expand_shared_plan(host, op, inputs):
    """Check the actual adapter binding before inspecting a shared Prepare body."""
    if op in BASIS_COUNTS:
        header, plan, arg = "spectral_basis_plan.h", "SpectralBasisPlan", BASIS_COUNTS.get(op)
    elif op in GAT_MODES:
        header, plan, arg = "gat_plan.h", "GatPlan", f"GraphOpp::GatMode::{GAT_MODES.get(op)}"
    else:
        return host
    include = f'#include "../../{header}"'
    assert host.count(include) == 1
    assert f"using Plan = GraphOpp::{plan}<optiling::{op}TilingData, {arg}>;" in host
    assert f"using GraphAdapter = GraphOpp::Adapter<Plan, {inputs}, 2>;" in host
    shared = (GRAPH / header).read_text(encoding="utf-8")
    assert f"struct {plan}" in shared and "bool Prepare(" in shared
    return host.replace(include, shared)


def regular_ops():
    config = (GRAPH.parent / "cmake/variables.cmake").read_text(encoding="utf-8")
    skipped = config.split("set(MATCHEM_SKIP_OPERATORS", 1)[1].split("\n)", 1)[0]
    return sorted(
        path.parent.name
        for path in GRAPH.glob("*/CMakeLists.txt")
        if f'"graph/{path.parent.name}"' not in skipped
    )


@pytest.mark.parametrize("name", regular_ops())
def test_graph_msopgen_contract(name):
    root = GRAPH / name
    definition = (root / f"op_host/{name}_def.cpp").read_text(encoding="utf-8")
    header = (root / f"op_host/{name}_host.h").read_text(encoding="utf-8")
    kernel = (root / f"op_kernel/{name}_kernel.cpp").read_text(encoding="utf-8")
    (prototype,) = (root / "msopgen").glob("*.json")
    (spec,) = json.loads(prototype.read_text(encoding="utf-8"))
    assert spec["language"] == "cpp"
    assert re.findall(r"OP_ADD\((\w+)\)", definition) == [spec["op"]]
    if spec["op"] in BASIS_COUNTS:
        include = '#include "../../spectral_basis_def.h"'
        assert definition.count(include) == 1
        assert f'class {spec["op"]} : public SpectralBasisDef' in definition
        assert ": SpectralBasisDef(name)" in definition
        definition = definition.replace(include, (GRAPH / "spectral_basis_def.h").read_text(encoding="utf-8"))
    signature = header.split(f'aclnn{spec["op"]}(', 1)[1].split(");", 1)[0]
    pointers = re.findall(r"void\s*\*\s*(\w+)", signature)
    assert [item["name"] for item in spec["input_desc"]] == pointers[:-3]
    assert len(spec["output_desc"]) == 1

    # Each dtype column selects one kernel; CSR indices stay int32 in every column.
    types = ["float32"]
    if "_kernel_fp16(" in kernel:
        types.extend(["float16", "bfloat16"])
        for suffix in ("fp32", "fp16", "bf16"):
            assert f"_kernel_{suffix}(" in kernel
    for side in ("Input", "Output"):
        tensors = spec[f"{side.lower()}_desc"]
        names = re.findall(rf'this->{side}\("(\w+)"\)', definition)
        assert [item["name"] for item in tensors] == names
        for item in tensors:
            marker = f'this->{side}("{item["name"]}")'
            declaration = definition.split(marker, 1)[1].split(";", 1)[0]
            expected = ["int32"] * len(types) if "DT_INT32" in declaration else types
            assert item["type"] == expected
            assert item["format"] == ["ND"] * len(types)
            assert item["param_type"] == "required"

    attrs = re.findall(r'Attr\("(\w+)"\)\.AttrType\(REQUIRED\)\.(\w+)\(', definition)
    assert spec.get("attr", []) == [
        {"name": key, "param_type": "required", "type": kind.lower()}
        for key, kind in attrs
    ]
    assert [key for key, kind in attrs if kind == "Float"] == re.findall(
        r"\bfloat\s+(\w+)", signature
    )


@pytest.mark.parametrize("name", regular_ops())
def test_opp_entry_contract(name):
    root = GRAPH / name
    (prototype,) = (root / "msopgen").glob("*.json")
    (spec,) = json.loads(prototype.read_text(encoding="utf-8"))
    op = spec["op"]
    stem = re.sub(r"(?<!^)([A-Z])", r"_\1", op).lower()
    host = (root / f"opp/op_host/{stem}.cpp").read_text(encoding="utf-8")
    kernel = (root / f"opp/op_kernel/{stem}.cpp").read_text(encoding="utf-8")
    example = (root / f"opp/test_aclnn_{name}.cpp").read_text(encoding="utf-8")
    assert f'#include "{name}_def.h"' in host
    assert f'#include "{name}_kernel.h"' in kernel
    assert f"REGISTER_TILING_DATA_CLASS({op}," in host
    host = expand_shared_plan(host, op, len(spec["input_desc"]))
    layout = re.findall(r"TILING_DATA_FIELD_DEF\((\w+),\s*(\w+)\)", host)
    assert layout == device_layout(root, kernel)
    fields = [field for _, field in layout]
    assert fields and fields == re.findall(r"data\.set_(\w+)\(", host)
    assert len(re.findall(r"GetAttrPointer<", host)) == len(spec.get("attr", []))
    attr_types = {"float": "float", "bool": "bool", "int": "int64_t"}
    assert re.findall(r"GetAttrPointer<(\w+)>\((\d+)\)", host) == [
        (attr_types.get(attr["type"]), str(i)) for i, attr in enumerate(spec.get("attr", []))
    ]
    args = kernel.split(f"void {stem}(")[1].split(")")[0]
    names = re.findall(r"GM_ADDR (\w+)", args)
    assert names[-2:] == ["workspace", "tiling"]
    assert [key.lower() for key in names[:-3]] == [
        item["name"].replace("_", "") for item in spec["input_desc"]
    ]
    if re.search(r"^        workspace =", host, re.MULTILINE):
        common = (GRAPH / "graph_opp_host.h").read_text(encoding="utf-8")
        assert "GetLibApiWorkSpaceSize()" in common
        assert "workspace[0] = systemBytes + userBytes;" in common
        assert "GetUserWorkspace(workspace)" in kernel
    assert f"aclnn{op}GetWorkspaceSize(" in example
    assert f"s.Execute(aclnn{op}," in example
    assert "s.Expect<float>(out," in example
