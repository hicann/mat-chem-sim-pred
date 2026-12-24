# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cross-check the generated-package contract independently of CANN availability."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OP = "mpc_box_projected_rollout_fused"
INPUTS = ["x0", "u_init", "a", "b_mat", "x_ref", "q_diag", "r_diag", "u_min", "u_max"]
OUTPUTS = ["u_opt", "u0_cmd"]


def test_mpc_package_signature():
    (schema,) = json.loads((ROOT / "msopgen" / f"{OP}_msopgen.json").read_text())
    assert schema["op"] == "MpcBoxProjectedRolloutFused"
    assert schema["language"] == "cpp"
    host = (ROOT / "op_host" / f"{OP}.cpp").read_text()
    for group, names in [("Input", INPUTS), ("Output", OUTPUTS)]:
        assert schema[f"{group.lower()}_desc"] == [
            {"name": n, "param_type": "required", "format": ["ND"], "type": ["float"]}
            for n in names
        ]
        assert re.findall(rf'AddRequiredFloatNd{group}\("(\w+)"\)', host) == names
    assert schema["attr"] == [
        {"name": "num_iters", "param_type": "required", "type": "int"},
        {"name": "step_size", "param_type": "required", "type": "float"},
    ]
    assert re.findall(r'Attr\("(\w+)"\)\.AttrType\(REQUIRED\)\.(\w+)\(', host) == [
        ("num_iters", "Int"), ("step_size", "Float")
    ]
    kernel = (ROOT / "op_kernel" / f"{OP}.cpp").read_text()
    assert re.findall(r"GM_ADDR\s+(\w+)", kernel) == INPUTS + OUTPUTS + ["workspace", "tiling"]
    assert f"void {OP}(" in kernel
    assert "GET_TILING_DATA(data, tiling)" in kernel


def test_mpc_direct_and_packaged_tiling_agree():
    raw = (ROOT / "op_host/mpc_box_projected_rollout_tiling.h").read_text()
    packaged = (ROOT / "op_host" / f"{OP}_tiling.h").read_text()
    fields = re.findall(r"TILING_DATA_FIELD_DEF\((\w+), (\w+)\)", packaged)
    assert fields == re.findall(r"(uint32_t|float) (\w+);", raw)
    assert len(fields) == 6
    host = (ROOT / "op_host" / f"{OP}.cpp").read_text()
    assert re.findall(r"data\.set_(\w+)\(", host) == [name for _, name in fields]
    for entry in [ROOT / "op_kernel" / f"{OP}.cpp", ROOT / "direct/mpc_box_projected_rollout_kernel.cpp"]:
        source = entry.read_text()
        assert '#include "mpc_box_projected_rollout_impl.h"' in source
        assert "kernel.Process();" in source
