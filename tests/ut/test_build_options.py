# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side regression tests for scripts/build_options.sh argument validation."""

import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PARSE_SCRIPT = """
source scripts/lib/common.sh
source scripts/build_options.sh
DEFAULT_SOC=Ascend910B1
"""


def run_parse(*args):
    with tempfile.TemporaryDirectory() as tmp_dir:
        script = Path(tmp_dir) / "run_parse.sh"
        script.write_text(
            "#!/bin/bash" + chr(10) + PARSE_SCRIPT + 'parse_args "$@"' + chr(10),
            encoding="utf-8",
        )
        script.chmod(0o755)
        return subprocess.run(
            [str(script), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.mark.parametrize(
    "args",
    [
        ("--soc=Ascend910B1",),
        ("--ops=lennard_jones,pinn",),
        ("-j16",),
        ("-O2", "--test"),
        ("-f", "pr_filelist.txt", "--skip-check"),
        ("--python", "md/lennard_jones"),
        ("--scope=md/", "--common-dirs=md/common"),
        ("--package", "--package-out=build_out/opp", "--framework=tf"),
    ],
)
def test_valid_arguments_are_accepted(args):
    result = run_parse(*args)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "args",
    [
        ("-j0",),
        ("-j-1",),
        ("-jabc",),
        ("-f", "--test"),
        ("-f",),
        ("--python", "--all"),
        ("--python",),
        ("--ops=",),
        ("--ops=,,,",),
        ("--ops=complex_mul,",),
        ("--ops=,complex_mul",),
        ("--ops=a,,b",),
        ("--soc=",),
        ("--scope=",),
        ("--common-dirs=",),
        ("--package-out=",),
        ("--framework=",),
        ("--bad-option",),
        ("-x",),
    ],
)
def test_invalid_arguments_are_rejected(args):
    result = run_parse(*args)
    assert result.returncode != 0, f"expected failure for {args}, got success"
    assert "ERROR" in result.stderr
